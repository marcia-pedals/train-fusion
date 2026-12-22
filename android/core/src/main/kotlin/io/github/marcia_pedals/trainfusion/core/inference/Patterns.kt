package io.github.marcia_pedals.trainfusion.core.inference

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.io.InputStream
import java.time.Instant
import java.time.LocalTime
import java.time.ZoneId
import java.time.ZonedDateTime
import kotlin.math.floor

/**
 * One directed stop pattern the station layer weighs (model/patterns.py, StopPattern): the
 * stations a train serves, in the order it serves them, and how likely it is.
 * A port of ios/TrainRecorder/Inference/Patterns.swift.
 */
class StopPattern(
    val stops: IntArray,  // station indices in travel order
    val direction: Int,  // 0 south (index increasing), 1 north
    val prior: Double,
    val pSkip: Double,  // per station skipped within `stops`
    val name: String,  // model/patterns.py's: "Limited SB (14 stops)", "unknown NB"
    val route: String,  // "Limited", "Local Weekday/Express", ...; "Unknown" for the fallback
    val isUnknown: Boolean,
) {
    companion object {
        /** The all-stations fallback in both directions, with all the prior (NB, then SB). */
        fun unknownOnly(stations: Int, pSkip: Double) = listOf(
            StopPattern(IntArray(stations) { stations - 1 - it }, 1, 0.5, pSkip, "unknown NB", "Unknown", true),
            StopPattern(IntArray(stations) { it }, 0, 0.5, pSkip, "unknown SB", "Unknown", true),
        )

        /**
         * The odds against a stop pattern (or a station), next to the most likely, at which it
         * is probably not it: 10 to 1 is "strong evidence" on Jeffreys' scale, ln 10 = 2.3 nats
         * (3.3 bits) of information against it. The Belief tab shows those not in bold; the trip
         * is guessed among the rest.
         */
        const val RULED_OUT = 10.0

        /** The row key and name psf-view (and the Belief tab) collapses a pattern into: its route and direction ("Limited SB"). */
        fun row(route: String, isUnknown: Boolean, southbound: Boolean): Pair<String, String> {
            val name = (if (route.isEmpty()) (if (isUnknown) "Unknown" else "Pattern") else route) + if (southbound) " SB" else " NB"
            return Pair((if (isUnknown) "u:" else "k:") + name, name)
        }

        /** The rows not ruled out ([RULED_OUT]), of patterns and their probabilities. */
        fun plausibleRows(items: List<Pair<String, Double>>): Set<String> {
            val sum = LinkedHashMap<String, Double>()
            for ((row, p) in items) sum[row] = (sum[row] ?: 0.0) + p
            val best = sum.values.maxOrNull() ?: 0.0
            return sum.filter { it.value * RULED_OUT > best }.keys
        }
    }
}

/**
 * What the timetable says about one ride: the stop patterns for the station layer, and the
 * trips running then, each with its pattern and its scheduled times.
 */
class RideTimetable(val patterns: List<StopPattern>, val trips: List<Trip>, val started: Double /* Unix s of the recording's second 0 */) {
    class Trip(
        val name: String,  // what riders call it, e.g. "101"
        val pattern: Int,  // index into `patterns`
        val stops: IntArray,  // station indices in travel order
        val departures: DoubleArray,  // Unix s, scheduled at each of `stops`
    )

    private fun rowKeys() = patterns.map { StopPattern.row(it.route, it.isUnknown, it.direction == 0).first }

    /** Whether the only stop patterns not ruled out (on `patternP`) are the all-stations fallbacks: a train the timetable doesn't have. */
    fun onlyUnknown(patternP: DoubleArray): Boolean =
        StopPattern.plausibleRows(rowKeys().zip(patternP.toList())).all { it.startsWith("u:") }

    /** A stop of the ride: its station index and when its doors closed (Unix s). */
    class Closed(val station: Int, val closed: Double)

    /**
     * Which trip this is: among the trips of stop patterns not ruled out (on `patternP`), those
     * not scheduled to leave any stop of `stops` more than [EARLY_SLACK] after its doors
     * closed, and that serve every such station; of those, the one scheduled to leave the
     * latest of them latest (the least late). null if none.
     */
    fun trip(patternP: DoubleArray, stops: List<Closed>): Trip? {
        val rows = rowKeys()
        val plausible = StopPattern.plausibleRows(rows.zip(patternP.toList()))
        val last = stops.lastOrNull() ?: return null
        var best: Trip? = null
        var bestAt = 0.0
        for (trip in trips) {
            if (rows[trip.pattern] !in plausible) continue
            val fits = stops.all { s ->
                val i = trip.stops.indexOf(s.station)
                i >= 0 && trip.departures[i] <= s.closed + EARLY_SLACK
            }
            val k = trip.stops.indexOf(last.station)
            if (!fits || k < 0) continue
            if (best == null || trip.departures[k] > bestAt) { best = trip; bestAt = trip.departures[k] }
        }
        return best
    }

    companion object {
        /**
         * Late, in s, past which a train is still taken to be the trip scheduled to leave a
         * station after the doors there closed (trains don't leave early; the doors close a
         * little before it leaves).
         */
        const val EARLY_SLACK = 150.0

        /** Only the all-stations fallback, and no trips. */
        fun unknown(model: Model, started: Double) = RideTimetable(
            StopPattern.unknownOnly(model.track.stations.size, model.patterns.getValue("P_SKIP_UNKNOWN")), emptyList(), started,
        )
    }
}

/**
 * A static GTFS feed as app/export.py writes it (gtfs.json): every trip's name, service,
 * route, scheduled span, stations (indices into the track's) and times, and the service
 * calendar.
 */
@Suppress("PropertyName")  // the JSON's own names
@Serializable
class Schedule(
    val feed: String,
    val trips: List<Trip>,
    val calendar: List<Service>,
    val calendar_dates: Map<String, List<Change>>,  // YYYY-MM-DD -> in the feed's order
) {
    @Serializable
    class Trip(
        val name: String,
        val service: String,
        val route: String,
        val start: Int, val end: Int,  // s since the service day's GTFS midnight
        val direction: Int,
        val stops: List<Int>,
        val times: List<Int>,  // s since the service day's GTFS midnight, scheduled at each of `stops`
    )

    @Serializable
    class Service(
        val service: String,
        val days: List<Boolean>,  // Monday first
        val start: String, val end: String,  // YYYY-MM-DD, inclusive
    )

    @Serializable class Change(val service: String, val added: Boolean)  // a calendar_dates row

    /**
     * The service day of `unix` (the local date, less a day before the cutoff, 03:00): the
     * services running that day, and its GTFS time 0 (Unix s: local noon less 12 h).
     */
    private fun serviceDay(unix: Double, model: Model): Pair<Set<String>, Double> {
        val seconds = floor(unix)
        val local = Instant.ofEpochSecond(seconds.toLong(), ((unix - seconds) * 1e9).toLong()).atZone(ZONE)
        var noon = ZonedDateTime.of(local.toLocalDate(), LocalTime.NOON, ZONE)
        if (local.hour < model.patterns.getValue("SERVICE_DAY_CUTOFF_HOURS").toInt()) noon = noon.minusDays(1)
        val day = "%04d-%02d-%02d".format(noon.year, noon.monthValue, noon.dayOfMonth)
        val weekday = noon.dayOfWeek.value - 1  // Monday 0
        val active = calendar.filter { it.days[weekday] && it.start <= day && day <= it.end }.map { it.service }.toMutableSet()
        for (e in calendar_dates[day] ?: emptyList()) if (e.added) active.add(e.service) else active.remove(e.service)
        return active to noon.toEpochSecond() - 12.0 * 3600
    }

    /**
     * The trip named `name` running on the service day of `unix`: its stations (indices into
     * the track's) and when it is scheduled to leave each (Unix s); null if none is.
     */
    fun trip(named: String, unix: Double, model: Model): Pair<List<Int>, List<Double>>? {
        val (active, origin) = serviceDay(unix, model)
        val trip = trips.firstOrNull { it.name == named && it.service in active } ?: return null
        return trip.stops to trip.times.map { origin + it }
    }

    /**
     * The timetable for a ride starting at `unix`. Its stop patterns are model/patterns.py's
     * (from_zip): the trips running that service day within the buffer either side, grouped by
     * the stations they serve, each group's prior its share of those trips (all together
     * 1 - P_UNKNOWN), and in each direction an all-stations fallback. Only the fallback, and no
     * trips, when the feed has no trips then.
     */
    fun timetable(unix: Double, model: Model): RideTimetable {
        val c = model.patterns
        val n = model.track.stations.size
        val (active, origin) = serviceDay(unix, model)
        val t = unix - origin

        // per pattern (stations, direction), in the order first seen: its trips, and theirs per route
        class Group(val stops: List<Int>, val direction: Int) {
            var count = 0
            val routes = ArrayList<Pair<String, Int>>()
        }
        val groups = ArrayList<Group>()
        val index = HashMap<Pair<Int, List<Int>>, Int>()
        val running = ArrayList<Pair<Trip, Int>>()
        val buffer = c.getValue("BUFFER_S")
        for (trip in trips) {
            if (trip.service !in active || !(trip.start - buffer <= t && t <= trip.end + buffer)) continue
            val g = index.getOrPut(Pair(trip.direction, trip.stops)) { groups.add(Group(trip.stops, trip.direction)); groups.size - 1 }
            running.add(Pair(trip, g))
            groups[g].count += 1
            if (trip.route.isNotEmpty()) {
                val routes = groups[g].routes
                val r = routes.indexOfFirst { it.first == trip.route }
                if (r >= 0) routes[r] = Pair(trip.route, routes[r].second + 1) else routes.add(Pair(trip.route, 1))
            }
        }
        val total = groups.sumOf { it.count }
        if (total <= 0) return RideTimetable.unknown(model, unix)

        val pUnknown = c.getValue("P_UNKNOWN")
        val out = ArrayList<StopPattern>()
        val patternOf = IntArray(groups.size) { -1 }  // group -> its pattern in `out`
        // northbound first; within a direction by route name, then most trips, then stations; then the fallback
        class Mine(val route: String, val count: Int, val stops: List<Int>, val group: Int)
        for ((direction, label) in listOf(1 to "NB", 0 to "SB")) {
            val all = if (direction == 1) IntArray(n) { n - 1 - it } else IntArray(n) { it }
            val mine = ArrayList<Mine>()
            for ((i, g) in groups.withIndex()) {
                if (g.direction != direction) continue
                // most trips first; ties in the order first seen (a stable sort)
                val routes = g.routes.sortedByDescending { it.second }
                mine.add(Mine(routes.joinToString("/") { it.first }, g.count, g.stops, i))
            }
            mine.sortWith { a, b ->
                when {
                    a.route != b.route -> a.route.compareTo(b.route)
                    a.count != b.count -> b.count.compareTo(a.count)
                    else -> lexicographic(a.stops, b.stops)
                }
            }
            for (g in mine) {
                val name = (if (g.route.isEmpty()) "" else g.route + " ") + "$label (${g.stops.size} stops)"
                patternOf[g.group] = out.size
                out.add(StopPattern(g.stops.toIntArray(), direction, (1 - pUnknown) * g.count / total,
                    c.getValue("P_SKIP_KNOWN"), name, g.route, false))
            }
            if (pUnknown > 0) {
                out.add(StopPattern(all, direction, pUnknown / 2, c.getValue("P_SKIP_UNKNOWN"), "unknown $label", "Unknown", true))
            }
        }
        val tripsOut = running.map { (trip, g) ->
            RideTimetable.Trip(trip.name, patternOf[g], trip.stops.toIntArray(), DoubleArray(trip.times.size) { origin + trip.times[it] })
        }
        return RideTimetable(out, tripsOut, unix)
    }

    companion object {
        private val ZONE: ZoneId = ZoneId.of("America/Los_Angeles")
        private val json = Json { ignoreUnknownKeys = true }

        fun load(stream: InputStream): Schedule = stream.use { json.decodeFromString(serializer(), it.reader().readText()) }
        fun load(file: File): Schedule = load(file.inputStream())

        /**
         * The timetable for a ride that started at `startedUnix` from `schedule`, if both are
         * known; null (the station layer then uses only the all-stations fallback, and there is
         * no trip to guess) if not.
         */
        fun timetable(schedule: Schedule?, startedUnix: Double?, model: Model): RideTimetable? {
            if (schedule == null || startedUnix == null) return null
            return schedule.timetable(startedUnix, model)
        }

        private fun lexicographic(a: List<Int>, b: List<Int>): Int {
            for (i in 0 until minOf(a.size, b.size)) if (a[i] != b[i]) return a[i].compareTo(b[i])
            return a.size.compareTo(b.size)
        }
    }
}
