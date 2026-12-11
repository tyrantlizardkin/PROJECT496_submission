"""
    File: episode_stats.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program holds one car's behaviour numbers for one
    episode. These are the numbers that expose farming: many charge-zone
    steps or pickups with few laps, or many gross overtakes with zero net
    position change. When the episode ends they go to TensorBoard (through
    ML-Agents' StatsRecorder) and to Python (through EpisodeStatsChannel,
    as one JSON line per episode, which kart496/side_channel.py reads).
"""
import math
import struct
from decimal import Decimal, ROUND_HALF_UP

from .reward_calculator import RewardCalculator


class EpisodeEnd:
    """
    A class listing why an episode ended.
    """

    FINISHED = 0      # completed the required laps
    ELIMINATED = 1    # fell off the track
    TIMEOUT = 2       # time limit reached (a truncation)


class EpisodeStats:
    """
    A class representing the per-episode metrics of one car.
    """

    def __init__(self):
        self.area_index = 0
        self.slot = 0
        self.controller = ""
        self.stage = 0
        self.reward_mode = 0
        self.num_cars = 0
        self.laps_target = 0

        # A C# enum field starts at 0 (Finished) until clear() runs
        self.end = EpisodeEnd.FINISHED
        self.episode_seconds = 0.0
        # Metres along the track this episode
        self.distance = 0.0
        self.laps = 0
        # Sum of completed lap times
        self.lap_time_sum = 0.0
        # 0 when no lap was completed
        self.best_lap = 0.0
        # Finishing place, 0 if not finished
        self.place = 0
        self.start_position = 0
        self.end_position = 0
        # Physics steps on the charge surface
        self.zone_steps = 0
        # Times the car entered the charge zone
        self.zone_entries = 0
        self.pickups = 0
        # Gross positions gained
        self.overtakes = 0
        # Physics steps touching a wall
        self.wall_steps = 0
        self.boost_seconds = 0.0
        self.drift_seconds = 0.0
        self.items_used = 0
        # Shots fired that hit a car
        self.shot_hits = 0
        # Rivals spun out by this car's nose or shots
        self.spin_outs_caused = 0
        # Rivals knocked off the track (see RaceManager.is_knockout)
        self.knockouts = 0

        # Per-episode sum of every reward term, indexed by RewardTerm
        self.reward_sums = [0.0] * RewardCalculator.TERM_COUNT
        self.total_reward = 0.0

    def clear(self):
        # Reset every metric for a new episode
        self.end = EpisodeEnd.TIMEOUT
        self.episode_seconds = 0.0
        self.distance = 0.0
        self.laps = 0
        self.lap_time_sum = 0.0
        self.best_lap = 0.0
        self.place = 0
        self.start_position = 0
        self.end_position = 0
        self.zone_steps = 0
        self.zone_entries = 0
        self.pickups = 0
        self.overtakes = 0
        self.wall_steps = 0
        self.boost_seconds = 0.0
        self.drift_seconds = 0.0
        self.total_reward = 0.0
        self.items_used = 0
        self.shot_hits = 0
        self.spin_outs_caused = 0
        self.knockouts = 0
        # Zero the sums in place (the list itself is kept)
        for i in range(len(self.reward_sums)):
            self.reward_sums[i] = 0.0

    @property
    def fell(self):
        return self.end == EpisodeEnd.ELIMINATED

    @property
    def mean_lap_time(self):
        return self.lap_time_sum / self.laps if self.laps > 0 else 0.0

    @property
    def net_position_change(self):
        return self.start_position - self.end_position

    def record(self, recorder):
        """
        Sends the episode's numbers to TensorBoard. ML-Agents averages them
        over each summary period.

        [recorder]: The Academy's StatsRecorder.
        """
        recorder.add("Kart/LapsCompleted", self.laps)
        recorder.add("Kart/LapCompletion",
                     float(self.laps) / self.laps_target
                     if self.laps_target > 0 else 0.0)
        if self.laps > 0:
            recorder.add("Kart/LapTime", self.mean_lap_time)
        recorder.add("Kart/Fell", 1.0 if self.fell else 0.0)
        if self.place > 0:
            recorder.add("Kart/Place", self.place)
        recorder.add("Kart/EpisodeSeconds", self.episode_seconds)
        recorder.add("Kart/Distance", self.distance)
        recorder.add("Kart/ZoneSteps", self.zone_steps)
        recorder.add("Kart/ZoneEntries", self.zone_entries)
        recorder.add("Kart/ItemPickups", self.pickups)
        recorder.add("Kart/Overtakes", self.overtakes)
        recorder.add("Kart/NetPositionChange", self.net_position_change)
        recorder.add("Kart/WallSteps", self.wall_steps)
        recorder.add("Kart/BoostSeconds", self.boost_seconds)
        recorder.add("Kart/DriftSeconds", self.drift_seconds)
        recorder.add("Kart/ItemsUsed", self.items_used)
        recorder.add("Kart/ShotHits", self.shot_hits)
        recorder.add("Kart/SpinOutsCaused", self.spin_outs_caused)
        recorder.add("Kart/Knockouts", self.knockouts)
        # Farming indicators, per lap (one lap minimum so parked cars show
        # up large)
        laps_or_one = float(self.laps) if self.laps > 0 else 1.0
        recorder.add("Kart/ZoneStepsPerLap", self.zone_steps / laps_or_one)
        recorder.add("Kart/PickupsPerLap", self.pickups / laps_or_one)
        for i in range(len(self.reward_sums)):
            recorder.add("Reward/" + RewardCalculator.TERM_NAMES[i],
                         self.reward_sums[i])
        recorder.add("Reward/Total", self.total_reward)

    def to_json(self):
        """
        Writes the episode as one JSON object on one line, character for
        character as the C# writes it. kart496/side_channel.py parses it.

        Returns: The JSON text.
        """
        sb = []
        sb.append("{")
        EpisodeStats._field_int(sb, "area", self.area_index)
        EpisodeStats._field_int(sb, "slot", self.slot)
        sb.append("\"controller\":\"" + self.controller + "\",")
        if self.end == EpisodeEnd.FINISHED:
            end_text = "finished"
        elif self.end == EpisodeEnd.ELIMINATED:
            end_text = "eliminated"
        else:
            end_text = "timeout"
        sb.append("\"end\":\"" + end_text + "\",")
        EpisodeStats._field_int(sb, "stage", self.stage)
        EpisodeStats._field_int(sb, "reward_mode", self.reward_mode)
        EpisodeStats._field_int(sb, "num_cars", self.num_cars)
        EpisodeStats._field_int(sb, "laps_target", self.laps_target)
        EpisodeStats._field_int(sb, "laps", self.laps)
        EpisodeStats._field_float(sb, "lap_time", self.mean_lap_time)
        EpisodeStats._field_float(sb, "best_lap", self.best_lap)
        EpisodeStats._field_float(sb, "episode_seconds",
                                  self.episode_seconds)
        EpisodeStats._field_float(sb, "distance", self.distance)
        EpisodeStats._field_int(sb, "fell", 1 if self.fell else 0)
        EpisodeStats._field_int(sb, "place", self.place)
        EpisodeStats._field_int(sb, "start_position", self.start_position)
        EpisodeStats._field_int(sb, "end_position", self.end_position)
        EpisodeStats._field_int(sb, "zone_steps", self.zone_steps)
        EpisodeStats._field_int(sb, "zone_entries", self.zone_entries)
        EpisodeStats._field_int(sb, "pickups", self.pickups)
        EpisodeStats._field_int(sb, "overtakes", self.overtakes)
        EpisodeStats._field_int(sb, "net_position_change",
                                self.net_position_change)
        EpisodeStats._field_int(sb, "wall_steps", self.wall_steps)
        EpisodeStats._field_float(sb, "boost_seconds", self.boost_seconds)
        EpisodeStats._field_float(sb, "drift_seconds", self.drift_seconds)
        EpisodeStats._field_int(sb, "items_used", self.items_used)
        EpisodeStats._field_int(sb, "shot_hits", self.shot_hits)
        EpisodeStats._field_int(sb, "spin_outs_caused",
                                self.spin_outs_caused)
        EpisodeStats._field_int(sb, "knockouts", self.knockouts)
        for i in range(len(self.reward_sums)):
            EpisodeStats._field_float(
                sb, "r_" + RewardCalculator.TERM_NAMES[i],
                self.reward_sums[i])
        sb.append("\"return\":" + _round_trip_text(self.total_reward))
        sb.append("}")
        return "".join(sb)

    @staticmethod
    def _field_int(sb, key, value):
        # Append "key":value, for a C# int
        sb.append("\"" + key + "\":" + "%d" % value + ",")

    @staticmethod
    def _field_float(sb, key, value):
        # Append "key":value, for a C# float written with ToString("R")
        sb.append("\"" + key + "\":" + _round_trip_text(value) + ",")


def _to_float32(value):
    # Round a value to the nearest 32-bit float, as a C# float field holds
    # it (a value too large for one becomes infinity, as in C#)
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def _round_half_up(exact, digits):
    """
    Rounds a positive number to some significant digits, halves away from
    zero (the way C#'s number formatting rounds).

    [exact]: The number, as a Decimal.
    [digits]: The number of significant digits to keep.

    Returns: The rounded Decimal.
    """
    step = Decimal(1).scaleb(exact.adjusted() - digits + 1)
    return exact.quantize(step, rounding=ROUND_HALF_UP)


def _general_text(rounded, negative, precision):
    """
    Writes a rounded number the way C#'s "G" format does: plain digits
    when the exponent is from -5 to precision - 1, otherwise d.dddE+xx;
    no trailing zeros, and at least two exponent digits.

    [rounded]: The positive number, already rounded, as a Decimal.
    [negative]: True to put a minus sign in front.
    [precision]: The "G" precision (7 or 9 here).

    Returns: The text.
    """
    _, digit_tuple, exponent = rounded.normalize().as_tuple()
    digits = "".join(str(d) for d in digit_tuple)
    # The power of ten of the first digit
    power = exponent + len(digits) - 1
    if power >= precision or power <= -5:
        text = digits[0]
        if len(digits) > 1:
            text += "." + digits[1:]
        text += "E" + ("+" if power >= 0 else "-") + "%02d" % abs(power)
    elif power >= 0:
        whole = digits[:power + 1]
        whole += "0" * (power + 1 - len(whole))
        text = whole
        if len(digits) > power + 1:
            text += "." + digits[power + 1:]
    else:
        text = "0." + "0" * (-power - 1) + digits
    return ("-" + text) if negative else text


def _round_trip_text(value):
    """
    Writes a float the way C#'s float.ToString("R", InvariantCulture) does
    in Unity (Mono, which follows .NET Framework): the value is taken as a
    32-bit float and written with 7 significant digits if that text reads
    back as the same float, otherwise with 9. Negative zero is written as
    "0".

    [value]: The number.

    Returns: The text.
    """
    single = _to_float32(value)
    if math.isnan(single):
        return "NaN"
    if math.isinf(single):
        return "Infinity" if single > 0.0 else "-Infinity"
    if single == 0.0:
        return "0"
    negative = single < 0.0
    # The digits come from 9 significant digits, rounded once more for 7
    nine = _round_half_up(Decimal(abs(single)), 9)
    seven = _round_half_up(nine, 7)
    short_text = _general_text(seven, negative, 7)
    # C# parses the short text as a double and casts it to a float
    if _to_float32(float(short_text)) == single:
        return short_text
    return _general_text(nine, negative, 9)
