"""
    File: ranking.py
    Author: Joshua P Carlson  
    Course: CSC 496 FA26
    Purpose: This program works out the race positions. The order is: cars
    that finished (in finishing order), then cars still running (the one
    furthest along the track first), then eliminated cars (the one that
    covered the most distance first). So an eliminated car always ranks
    below every finisher.
"""


class RacerStatus:
    """
    A class listing where a car stands in the race.
    """

    RUNNING = 0
    FINISHED = 1
    # Fell off: out for the rest of the race
    ELIMINATED = 2


class RankEntry:
    """
    A class representing the facts about one car that decide its race
    position (a struct in C#).
    """

    def __init__(self, status=RacerStatus.RUNNING, finish_order=0,
                 track_distance=0.0, distance_covered=0.0):
        """
        Makes an entry; the defaults are C#'s zero values.

        [status]: A RacerStatus value.
        [finish_order]: 1 for the first car to finish, 2 for the
                        second... (finished cars only).
        [track_distance]: Race distance from the start line in metres
                          (laps included).
        [distance_covered]: Metres driven this race (orders eliminated
                            cars).
        """
        self.status = status
        self.finish_order = finish_order
        self.track_distance = track_distance
        self.distance_covered = distance_covered


class Ranking:
    """
    A class holding the race position rules.
    """

    @staticmethod
    def compute(entries, count, positions):
        """
        Fills positions with 1-based race positions, one per entry.

        [entries]: The RankEntry of each car.
        [count]: How many entries to rank.
        [positions]: The list to fill.
        """
        for i in range(count):
            ahead = 0
            # Count the cars that rank ahead of this one
            for j in range(count):
                if j != i and Ranking.beats(entries[j], entries[i], j, i):
                    ahead += 1
            positions[i] = ahead + 1

    @staticmethod
    def beats(a, b, index_a, index_b):
        """
        Checks whether car a ranks ahead of car b. The index breaks exact
        ties so positions are unique.

        [a]: The first car's RankEntry.
        [b]: The second car's RankEntry.
        [index_a]: The first car's index.
        [index_b]: The second car's index.

        Returns: True if a ranks ahead of b.
        """
        group_a = Ranking._group(a.status)
        group_b = Ranking._group(b.status)
        if group_a != group_b:
            return group_a < group_b

        if a.status == RacerStatus.FINISHED:
            if a.finish_order != b.finish_order:
                return a.finish_order < b.finish_order
        elif a.status == RacerStatus.RUNNING:
            if a.track_distance != b.track_distance:
                return a.track_distance > b.track_distance
        else:
            if a.distance_covered != b.distance_covered:
                return a.distance_covered > b.distance_covered
        return index_a < index_b

    @staticmethod
    def _group(status):
        # Finished cars first, then running cars, then eliminated ones
        if status == RacerStatus.FINISHED:
            return 0
        if status == RacerStatus.RUNNING:
            return 1
        return 2
