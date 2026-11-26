from copy import copy
import datetime as dt
from common.helpers import *
from django import forms
from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib.auth.decorators import login_required, permission_required
from django.core.paginator import Paginator
from django.db.models import F, Count, Min, Max
from django.db.models.functions import TruncSecond, TruncDate, Length
from django.http import Http404
from django.http import JsonResponse
from django.shortcuts import render, redirect
from django.utils.timezone import localtime, make_aware, now
from django.utils.translation import ngettext
from sdr.app_settings import *
from sdr.models import *
from sdr.signals import *
import common.helpers
import common.utils.files
import common.utils.filters
import math
import monitor.settings
import numpy as np
import sdr.drawer
import sdr.utils.group
from sdr.utils.privacy_tone import detect_privacy_tone
import sdr.utils.satellites
import uuid
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode


def get_download_filename(name, id, extension, dt):
    return "%s%d_%s.%s" % (name, id, localtime(dt).strftime("%Y%m%d_%H%M%S"), extension)


def get_download_raw_iq_filename(name, id, type, extension, frequency, sample_rate, dt):
    return "%s%d_%s_%d_%d_%s.%s" % (name, id, localtime(dt).strftime("%Y%m%d_%H%M%S"), frequency, sample_rate, type, extension)


@login_required()
@permission_required("sdr.view_spectrogram", raise_exception=True)
def spectrograms(request):
    if AppSettings.get(AppSettingsKey.GAIN_TESTER_DATA_ENABLED):
        items = Spectrogram.objects
    else:
        items = Spectrogram.objects.exclude(source="gain tester")
    items = items.select_related("device").annotate(
        device_name=F("device__name"),
        datetime=F("begin_model_date"),
        date=TruncDate("begin_model_date"),
        samples=Length("labels") / 8,
        sample_rate=F("end_frequency") - F("begin_frequency"),
        frequency=F("begin_frequency") + (F("end_frequency") - F("begin_frequency")) / 2,
        duration=TruncSecond("end_real_date") - TruncSecond("begin_real_date"),
    )
    options_lists = common.utils.filters.get_options_lists(request, items, ["device_name", "source"])
    items = common.utils.filters.filter(request, items)
    items = common.utils.filters.order_by(request, items, ["-datetime", "frequency", "device_name"])
    page_size = int(request.GET.get("page_size", "100"))
    items = Paginator(items, page_size).get_page(request.GET.get("page"))
    return render(request, "spectrograms.html", dict({"items": items}, **options_lists))


@login_required()
@permission_required("sdr.view_spectrogram", raise_exception=True)
def spectrogram(request, spectrogram_id):
    mode = request.GET.get("mode", "static")
    spectrogram = Spectrogram.objects.annotate(
        samples=Length("labels") / 8,
        sample_rate=F("end_frequency") - F("begin_frequency"),
        frequency=F("begin_frequency") + (F("end_frequency") - F("begin_frequency")) / 2,
        duration=TruncSecond("end_real_date") - TruncSecond("begin_real_date"),
    ).get(id=spectrogram_id)
    return render(request, "spectrogram.html", {"spectrogram": spectrogram, "mode": mode})


@login_required()
@permission_required("sdr.view_spectrogram", raise_exception=True)
def spectrogram_data(request, spectrogram_id):
    format = request.GET.get("format", "image")
    s = Spectrogram.objects.get(id=spectrogram_id)
    if format == "image":
        filename = "tmp_%s.jpg" % uuid.uuid4().hex
        y_labels = np.frombuffer(s.labels, dtype=np.uint64)
        y_size = y_labels.size
        x_size = s.data_file.file.size // y_size
        data = np.memmap(s.data_file.path, dtype=np.int8, mode="r", shape=(y_size, x_size))

        kwargs = {"draw_frequency": False, "draw_power": False, "draw_time": False, "draw_data": False}
        data_type = request.GET.get("data", "")
        if data_type == "left":
            kwargs["draw_time"] = True
        elif data_type == "top":
            kwargs["draw_power"] = True
            kwargs["draw_frequency"] = True
        elif data_type == "main":
            kwargs["draw_data"] = True
        else:
            kwargs = {}

        drawer = sdr.drawer.Drawer(frequency_labels_count=(s.end_frequency - s.begin_frequency) // 200000, **kwargs)
        drawer.draw_spectrogram(data, filename, x_size, y_size, s.begin_frequency, s.end_frequency, y_labels)
        return file_response(filename, get_download_filename("spectrogram", s.id, "jpg", s.begin_real_date))
    elif format == "raw":
        filename = get_download_filename("spectrogram", s.id, "raw", s.begin_real_date)
        return redirect_file_response(filename, s.data_file.url)


def transmission_date_start(preset, current_time):
    today = localtime(current_time).date()
    calendar_starts = {
        "today": today,
        "yesterday": today - dt.timedelta(days=1),
        "this-week": today - dt.timedelta(days=today.weekday()),
        "this-month": today.replace(day=1),
    }
    if preset in calendar_starts:
        return make_aware(dt.datetime.combine(calendar_starts[preset], dt.time.min))
    rolling_days = {"last-2-days": 2, "last-7-days": 7, "last-31-days": 31}
    if preset in rolling_days:
        return current_time - dt.timedelta(days=rolling_days[preset])
    return None


@login_required()
@permission_required("sdr.view_transmission", raise_exception=True)
def transmissions(request):
    if AppSettings.get(AppSettingsKey.GAIN_TESTER_DATA_ENABLED):
        items = Transmission.objects
    else:
        items = Transmission.objects.exclude(source="gain tester")
    recording_status = "new_since" in request.GET
    visible_after = request.GET.get("recordings_after")
    try:
        new_since = int(request.GET["new_since"]) if recording_status else None
        visible_after = int(visible_after) if visible_after is not None else None
    except ValueError:
        return JsonResponse({"error": "Invalid recording cursor"}, status=400)
    if any(cursor is not None and not 0 <= cursor <= 2**63 - 1 for cursor in (new_since, visible_after)):
        return JsonResponse({"error": "Invalid recording cursor"}, status=400)
    latest_recording = items.aggregate(latest=Max("pk"))["latest"] or 0
    items = items.filter(pk__lte=latest_recording)
    if recording_status:
        items = items.filter(pk__gt=new_since)
        total_new = items.count()
    if visible_after is not None:
        items = items.filter(pk__gt=visible_after)
    items = (
        items.select_related("device")
        .select_related("group")
        .annotate(
            device_name=F("device__name"),
            group_name=F("group__name"),
            modulation=F("group__modulation"),
            datetime=F("begin_date"),
            duration=TruncSecond("end_date") - TruncSecond("begin_date"),
            frequency=F("begin_frequency") + (F("end_frequency") - F("begin_frequency")) / 2,
            class_name=F("audio_class__name"),
            class_subname=F("audio_class__subname"),
        )
    )
    if not recording_status:
        options_lists = common.utils.filters.get_options_lists(
            request, items, ["device_name", "modulation", "group_name", "class_name"]
        )
    date_preset = request.GET.get("date_preset", "")
    current_time = now()
    date_start = transmission_date_start(date_preset, current_time)
    filter_request = request
    if date_start is not None:
        date_end = current_time
        if date_preset == "yesterday":
            date_end = transmission_date_start("today", current_time)
        items = items.filter(datetime__gte=date_start, datetime__lt=date_end)
        filter_request = copy(request)
        filter_request.GET = request.GET.copy()
        for field in ("datetime", "datetime__gte", "datetime__lte"):
            filter_request.GET.pop(field, None)
    items = common.utils.filters.filter(filter_request, items)
    if recording_status:
        matching = items.count()
        return JsonResponse({
            "total": total_new,
            "matching": matching,
            "message": ngettext("%(count)d new recording", "%(count)d new recordings", total_new)
            % {"count": total_new},
            "filter_message": (
                ngettext("%(count)d matches your filters.", "%(count)d match your filters.", matching)
                % {"count": matching}
            ),
        }, headers={"Cache-Control": "no-store"})
    items = common.utils.filters.order_by(request, items, ["-datetime", "frequency"])
    page_size = int(request.GET.get("page_size", "100"))
    items = Paginator(items, page_size).get_page(request.GET.get("page"))
    advanced_fields = (
        "device_name__icontains", "modulation__icontains", "group_name__icontains",
        "class_name__icontains", "duration", "duration__gte", "duration__lte",
        "datetime", "frequency",
    )
    primary_fields = ("datetime__gte", "datetime__lte", "frequency__gte", "frequency__lte")
    has_advanced_filters = any(filter_request.GET.get(field) for field in advanced_fields)
    return render(request, "transmissions.html", {
        **options_lists,
        "items": items,
        "latest_recording": latest_recording,
        "recordings_after": visible_after,
        "has_advanced_filters": has_advanced_filters,
        "date_preset": date_preset if date_start is not None else "",
        "has_filters": date_start is not None or has_advanced_filters
        or any(filter_request.GET.get(field) for field in primary_fields),
    })


PLAYBACK_MODES = ("AM", "FM", "USB", "LSB")
CB_SCAN_MIN = 26_950_000
CB_SCAN_MAX = 27_430_000
# The 40 channel centers in frequency order. The five omitted frequencies
# between 26.965 MHz and 27.405 MHz are not voice channels.
CB_CENTERS = tuple(
    frequency for frequency in range(26_965_000, 27_405_001, 10_000)
    if frequency not in (26_995_000, 27_045_000, 27_095_000, 27_145_000, 27_195_000)
)


def default_playback_mode(recording):
    if CB_SCAN_MIN <= recording.middle_frequency() <= CB_SCAN_MAX:
        return "AM"
    return recording.group.modulation


def default_carrier_offset(recording):
    center = recording.middle_frequency()
    if CB_SCAN_MIN <= center <= CB_SCAN_MAX:
        return min(CB_CENTERS, key=lambda frequency: abs(frequency - center)) - center
    return 0


@login_required()
@permission_required("sdr.view_transmission", raise_exception=True)
def transmission(request, transmission_id):
    transmission = Transmission.objects.annotate(
        duration=TruncSecond("end_date") - TruncSecond("begin_date"),
        sample_rate=F("end_frequency") - F("begin_frequency"),
        frequency=F("begin_frequency") + (F("end_frequency") - F("begin_frequency")) / 2,
    ).get(id=transmission_id)
    privacy_tone = None
    privacy_tone_checked = False
    if transmission.group.modulation == "FM" and transmission.data_type == "uint8":
        try:
            privacy_tone = detect_privacy_tone(transmission.data_file.path, transmission.sample_rate)
            privacy_tone_checked = True
        except (OSError, ValueError):
            pass
    playback_mode = request.GET.get("mode", default_playback_mode(transmission))
    if playback_mode not in PLAYBACK_MODES:
        playback_mode = default_playback_mode(transmission)
    carrier_offset = request.GET.get("offset_hz", default_carrier_offset(transmission))
    playback_query = urlencode({"mode": playback_mode, "offset_hz": carrier_offset})
    return render(request, "transmission.html", {
        "transmission": transmission,
        "privacy_tone": privacy_tone,
        "privacy_tone_checked": privacy_tone_checked,
        "playback_modes": PLAYBACK_MODES,
        "playback_mode": playback_mode,
        "carrier_offset": carrier_offset,
        "playback_query": playback_query,
    })


@login_required()
@permission_required("sdr.view_transmission", raise_exception=True)
def transmission_data(request, transmission_id):
    format = request.GET.get("format")
    t = Transmission.objects.get(id=transmission_id)
    sample_rate = t.end_frequency - t.begin_frequency
    if format == "spectrogram":
        data = np.memmap(t.data_file.path, dtype=np.uint8, mode="r")
        filename = get_download_filename("transmission", t.id, "jpg", t.begin_date)
        data = make_spectrogram(data, sample_rate)
        drawer = sdr.drawer.Drawer(frequency_labels_count=8, draw_time=False, draw_power=True, text_size=16, text_stroke=2, min_width=1024)
        drawer.draw_spectrogram(data, filename, data.shape[1], data.shape[0], t.begin_frequency, t.end_frequency, list(range(data.shape[0])))
        return file_response(filename)
    elif format == "gqrx":
        filename = get_download_raw_iq_filename("transmission", t.id, "fc", "raw", t.middle_frequency(), sample_rate, t.begin_date)
        return streaming_file_response(filename, convert_uint8_to_float32_stream(t.data_file.path), t.data_file.size * 4)
    elif format == "raw_wav":
        filename = get_download_filename("transmission", t.id, "wav", t.begin_date)
        header = wav_header_from_cu8_pcm16(t.data_file.path, sample_rate)
        return streaming_file_response(filename, wav_stream_from_cu8_pcm16(t.data_file.path, sample_rate), len(header) + t.data_file.size * 2)
    elif format == "raw":
        filename = get_download_filename("transmission", t.id, "bin", t.begin_date)
        return redirect_file_response(filename, t.data_file.url)
    if format is not None:
        raise Http404
    mode = request.GET.get("mode", default_playback_mode(t)).upper()
    if mode not in PLAYBACK_MODES:
        return JsonResponse({"error": "Unsupported audio mode"}, status=400)
    carrier_offset = 0
    if mode in ("USB", "LSB"):
        try:
            carrier_offset = int(request.GET.get("offset_hz", default_carrier_offset(t)))
        except ValueError:
            return JsonResponse({"error": "The carrier offset must be a whole number of Hz"}, status=400)
        low, high = (300, 3000) if mode == "USB" else (-3000, -300)
        if carrier_offset + low - 250 <= -sample_rate / 2 or carrier_offset + high + 250 >= sample_rate / 2:
            return JsonResponse({"error": "The selected sideband extends outside the saved I/Q bandwidth"}, status=400)
    filename = get_download_filename("transmission", t.id, "wav", t.begin_date)
    with NamedTemporaryFile(suffix=".wav") as wav:
        sdr.signals.decode_audio(t.data_file.path, wav.name, mode, sample_rate, carrier_offset=carrier_offset)
        return file_response(wav.name, download_filename=filename, remove=False)


@staff_member_required()
@permission_required("sdr.change_group", raise_exception=True)
def groups(request, message_success="", message_error=""):
    items = Group.objects.annotate(bandwidth=F("end_frequency") - F("begin_frequency"), transmissions_count=Count("transmission"))
    options_lists = common.utils.filters.get_options_lists(request, items, ["name", "modulation"])
    items = common.utils.filters.filter(request, items)
    items = common.utils.filters.order_by(request, items, ["begin_frequency", "-bandwidth"])
    page_size = int(request.GET.get("page_size", "100"))
    items = Paginator(items, page_size).get_page(request.GET.get("page"))
    messages.success(request, message_success)
    messages.error(request, message_error)
    return render(request, "groups.html", dict({"items": items}, **options_lists))


@staff_member_required()
@permission_required("sdr.change_group", raise_exception=True)
def update_groups(request):
    sdr.utils.group.update_groups()


@staff_member_required()
@permission_required("sdr.change_group", raise_exception=True)
def add_group(request):
    try:
        name = request.GET["name"]
        begin_frequency = int(request.GET["begin_frequency"])
        end_frequency = int(request.GET["end_frequency"])
        modulation = request.GET["modulation"]
        Group.objects.get_or_create(name=name, begin_frequency=begin_frequency, end_frequency=end_frequency, modulation=modulation)
        sdr.utils.group.update_groups()
        return groups(request, "Success!", "")
    except:
        return groups(request, "", "Error!")


@staff_member_required()
@permission_required("sdr.change_group", raise_exception=True)
def delete_group(request, group_id):
    try:
        default_group_id = get_default_group_id()
        if int(group_id) == default_group_id:
            return groups(request, "", "Can not delete Default group!")
        else:
            Group.objects.get(id=group_id).transmission_set.update(group_id=default_group_id)
            Group.objects.filter(id=group_id).delete()
            sdr.utils.group.update_groups()
            return groups(request, "Success!", "")
    except:
        return groups(request, "", "Error!")


@staff_member_required()
@permission_required("sdr.change_device", raise_exception=True)
def config(request):
    return render(request, "config.html", {"mqtt": monitor.settings.MQTT})


@staff_member_required()
def logs(request):
    return common.utils.files.get_directory_as_archive_response([(monitor.settings.LOG_DIR, "logs")], "logs")


@staff_member_required()
def data(request):
    return common.utils.files.get_directory_as_archive_response([os.path.join(monitor.settings.BASE_DIR, "data")], "data")


@staff_member_required()
def all(request):
    return common.utils.files.get_directory_as_archive_response([(monitor.settings.LOG_DIR, "logs"), os.path.join(monitor.settings.BASE_DIR, "data")], "all")


class SatellitesForm(forms.Form):
    latitude = forms.FloatField()
    longitude = forms.FloatField()
    altitude = forms.FloatField()
    satellites = forms.CharField()

    def clean_satellites(self):
        try:
            raw = self.cleaned_data["satellites"]
            satellites = []
            for satellite in raw.split(","):
                if satellite.strip():
                    data = satellite.split(";")
                    satellites.append({"id": data[0], "name": data[1]})
            return satellites
        except ValueError:
            raise forms.ValidationError("Invalid satellites")


@login_required()
def satellites(request):
    is_json = common.helpers.is_json_request(request)
    form = SatellitesForm(request.GET)
    if form.is_valid():
        reader = sdr.utils.satellites.SatellitesFlightReader(
            form.cleaned_data["latitude"],
            form.cleaned_data["longitude"],
            form.cleaned_data["altitude"],
            True,
        )
        flights = reader.get_visible_satellites_flights(
            [
                {
                    "id": satellite["id"],
                    "name": satellite["name"],
                    "frequency": 0,
                    "bandwidth": 0,
                    "modulation": "",
                }
                for satellite in form.cleaned_data["satellites"]
            ],
            is_json,
        )
    else:
        flights = []

    if is_json:
        return JsonResponse(flights, safe=False)
    else:
        return render(request, "flights.html", {"flights": flights})


@staff_member_required()
def gain_tester(request):
    return render(request, "gain_tester.html", {"mqtt": monitor.settings.MQTT})


@login_required()
def gain_tests(request):
    items = GainTest.objects.all()
    items = common.utils.filters.filter(request, items)
    items = common.utils.filters.order_by(request, items, ["-datetime", "name"])
    page_size = int(request.GET.get("page_size", "100"))
    items = Paginator(items, page_size).get_page(request.GET.get("page"))
    return render(request, "gain_tests.html", {"items": items})


@login_required()
def gain_test(request, gain_test_id):
    gain_test = GainTest.objects.get(id=gain_test_id)
    devices = Device.objects.filter(name__startswith=gain_test.device_prefix)
    spectrograms = Spectrogram.objects.filter(device__in=devices).select_related("device").order_by("begin_real_date")
    real_date = Spectrogram.objects.filter(device__in=devices).aggregate(begin_real_date=Min("begin_real_date"), end_real_date=Max("end_real_date"))
    if len(spectrograms) == 0:
        raise Http404()
    spectrogram = spectrograms[0]
    return render(request, "gain_test.html", {"name": gain_test.name, "spectrogram": spectrogram, "spectrograms": spectrograms} | real_date)


@staff_member_required()
def settings(request):
    if request.method == "POST":
        form = AppSettingsForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, "Settings updated successfully!")
            return redirect("sdr_settings")
    else:
        form = AppSettingsForm()
        form.load_initial()
    return render(request, "app_settings.html", {"form": form})
