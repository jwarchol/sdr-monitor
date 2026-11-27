from django import template
import humanize
from sdr.utils.cb_channels import nearest_cb_channel

register = template.Library()


def append(str, unit, value, current_unit):
    if value == 0:
        return (str, unit)
    else:
        if str == "":
            return ("%d" % value, current_unit)
        else:
            return ("%s.%03d" % (str, value), unit)


def frequency(value, force_segment=None):
    try:
        value = int(value)
        if value == 0:
            return "0 Hz"
        (str, unit) = ("", "")
        (str, unit) = append(str, unit, value // 1000000000, "GHz")
        (str, unit) = append(str, unit, (value // 1000000) % 1000, "MHz")
        (str, unit) = append(str, unit, (value // 1000) % 1000, "kHz")
        (str, unit) = append(str, unit, value % 1000, "Hz")
        return "%s %s" % (str, unit)
    except:
        return value


def natural_size(value):
    return humanize.naturalsize(value, True)


def big_number(value):
    return humanize.intcomma(value).replace(",", " ")


register.filter("frequency", frequency)
register.filter("natural_size", natural_size)
register.filter("big_number", big_number)


# FCC 47 CFR 95.1763. Frequencies are in Hz, including GMRS repeater inputs.
GMRS_FRS_CHANNELS = (
    *((462_562_500 + index * 25_000, index + 1, False) for index in range(7)),
    *((467_562_500 + index * 25_000, index + 8, False) for index in range(7)),
    *((462_550_000 + index * 25_000, index + 15, False) for index in range(8)),
    *((467_550_000 + index * 25_000, index + 15, True) for index in range(8)),
)
CHANNEL_TOLERANCE_HZ = 5_000


@register.filter
def gmrs_frs_channel(value):
    """Return a channel guess only within 5 kHz of a channel center."""
    try:
        measured = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    center, channel, repeater_input = min(GMRS_FRS_CHANNELS, key=lambda entry: abs(entry[0] - measured))
    if abs(center - measured) <= CHANNEL_TOLERANCE_HZ:
        return {"number": channel, "repeater_input": repeater_input}
    return None


@register.filter
def frequency_mhz(value):
    return f"{int(value) / 1_000_000:.6f}".rstrip("0").rstrip(".") + " MHz"



@register.filter
def cb_channel(value):
    """Return a channel guess within 4 kHz of a CB center."""
    try:
        frequency = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    channel, center = nearest_cb_channel(frequency)
    if abs(center - frequency) <= 4_000:
        return channel
    return None
