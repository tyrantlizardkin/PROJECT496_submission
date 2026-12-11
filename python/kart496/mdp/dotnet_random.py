"""
    File: dotnet_random.py
    Author: Microsoft (the original System.Random in .NET, in C#; this
    file re-implements it in Python)
    Course: CSC 496 FA26
    Purpose: This program is an exact copy of C#'s System.Random (the
    seeded subtractive generator .NET and Unity's Mono use), so that code
    which draws from new System.Random(seed) draws the same numbers in
    Python. The C# does its math in 32-bit ints, which wrap around when
    they overflow; _wrap32 does the same here.
"""

INT_MAX = 2147483647
INT_MIN = -2147483648
MSEED = 161803398


def _wrap32(value):
    # Wrap a Python int the way a C# int overflows
    return (value + 2 ** 31) % 2 ** 32 - 2 ** 31


class DotNetRandom:
    """
    A class representing System.Random with a seed.
    """

    def __init__(self, seed):
        """
        Fills the generator's 56-number table from the seed.

        [seed]: Any int.
        """
        self._seed_array = [0] * 56
        subtraction = INT_MAX if seed == INT_MIN else abs(seed)
        mj = _wrap32(MSEED - subtraction)
        self._seed_array[55] = mj
        mk = 1
        ii = 0
        for i in range(1, 55):
            ii += 21
            if ii >= 55:
                ii -= 55
            self._seed_array[ii] = mk
            mk = _wrap32(mj - mk)
            if mk < 0:
                mk += INT_MAX
            mj = self._seed_array[ii]
        # Stir the table four times
        for k in range(1, 5):
            for i in range(1, 56):
                n = i + 30
                if n >= 55:
                    n -= 55
                self._seed_array[i] = _wrap32(self._seed_array[i]
                                              - self._seed_array[1 + n])
                if self._seed_array[i] < 0:
                    self._seed_array[i] += INT_MAX
        self._inext = 0
        self._inextp = 21

    def _internal_sample(self):
        # The next raw number, 0 <= n < INT_MAX
        loc_inext = self._inext + 1
        if loc_inext >= 56:
            loc_inext = 1
        loc_inextp = self._inextp + 1
        if loc_inextp >= 56:
            loc_inextp = 1
        result = _wrap32(self._seed_array[loc_inext]
                         - self._seed_array[loc_inextp])
        if result == INT_MAX:
            result -= 1
        if result < 0:
            result += INT_MAX
        self._seed_array[loc_inext] = result
        self._inext = loc_inext
        self._inextp = loc_inextp
        return result

    def _sample(self):
        return self._internal_sample() * (1.0 / INT_MAX)

    def _sample_for_large_range(self):
        result = self._internal_sample()
        if self._internal_sample() % 2 == 0:
            result = -result
        value = float(result)
        value += INT_MAX - 1
        value /= 2 * INT_MAX - 1
        return value

    def next_double(self):
        """
        Draws a float in [0, 1).

        Returns: The number.
        """
        return self._sample()

    def next(self, low=None, high=None):
        """
        Draws an int: next() in [0, INT_MAX), next(high) in [0, high),
        next(low, high) in [low, high).

        [low]: The smallest value (or the top, if high is not given).
        [high]: The top of the range (not included).

        Returns: The number.
        """
        if low is None:
            return self._internal_sample()
        if high is None:
            low, high = 0, low
        if low > high:
            raise ValueError("low must not be greater than high")
        span = high - low
        if span <= INT_MAX:
            return int(self._sample() * span) + low
        return int(self._sample_for_large_range() * span) + low
