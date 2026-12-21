package io.github.danielkarp.trainfusion.core.recording

import io.github.danielkarp.trainfusion.core.inference.Belief
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.put
import java.io.File
import java.util.Date

/**
 * One ride: its Train Measurements (timings, and what was typed in about the train), kept
 * after its recording is deleted from the phone; what's shared (docs/api.md,
 * "Measurements"). As ios/TrainRecorder/RecordingStore.swift's `Ride`.
 */
@Serializable
data class Ride(
    val id: String,
    val started: Double? = null,
    val ended: Double? = null,
    val stoppedProperly: Boolean = false,
    val appVersion: String? = null,
    val train: Train? = null,
    val direction: String? = null,
    val stationConfidence: Double? = null,
    val stops: List<Stop> = emptyList(),
    /**
     * The trip the model inferred, from meta.json (not shared, so null for rides made from what
     * the server has, and for recordings from before it was saved).
     */
    val inferredTrip: SavedTrip? = null,
    val upload: Upload = Upload.UNDECIDED,
    /** When its Train Measurements were shared (unix seconds), if they are. */
    val sharedAt: Double? = null,
    /** To be shared as soon as possible (it ended with sharing on). */
    val sharePending: Boolean? = null,
    /** What's shared is marked for deletion (the server says so; `RideStore.syncSharing`). Counts as not shared; sharing again from History undoes it. */
    val measurementsDeletionRequested: Boolean? = null,
    val recordingDeletionRequested: Boolean? = null,
    /** The generated sample ride (`SampleRide`): plays back, is never shared. */
    val sample: Boolean? = null,
) {
    @Serializable
    data class Stop(
        val station: String? = null,
        val firstStationary: Double? = null,  // unix seconds, NTP-corrected when the recording had NTP
        val lastStationary: Double? = null,  // unix seconds, when the train started moving again (null if still stopped at the end)
        val doorsOpened: Double? = null,  // unix seconds, NTP-corrected
        val doorsClosed: Double? = null,
        val scheduledDeparture: Double? = null,  // unix seconds: when the trip was scheduled to leave its station
    )

    /** What was typed in: the trip override, the car, and where in it (`end` is null in rides.json from before it). */
    @Serializable
    data class Train(val trip: Int? = null, val car: Int? = null, val position: String = "unspecified", val end: String? = null) {
        companion object {
            /** From meta.json's `ride` or the API's `train`; null with neither a trip nor a car. */
            fun from(json: JsonObject): Train? {
                val trip = (json["trip_number"] as? JsonPrimitive)?.intOrNull
                val car = (json["car_number"] as? JsonPrimitive)?.intOrNull
                if (trip == null && car == null) return null
                return Train(trip, car, (json["car_position"] as? JsonPrimitive)?.contentOrNull() ?: "unspecified",
                    (json["car_end"] as? JsonPrimitive)?.contentOrNull() ?: "unspecified")
            }
        }
    }

    /** meta.json's `inferred.trip`, as saved (Belief.Trip's `status` and `name`). */
    @Serializable
    data class SavedTrip(val status: String, val name: String? = null) {
        val trip: Belief.Trip? get() = Belief.Trip.from(status, name)
    }

    /**
     * Whether the recording is to be uploaded. Settled (may be deleted from the phone):
     * uploaded, declined, tooLarge.
     */
    @Serializable
    enum class Upload {
        @SerialName("undecided") UNDECIDED,  // not asked yet (or from before uploads were asked about)
        @SerialName("declined") DECLINED,
        @SerialName("wanted") WANTED,  // queued or uploading
        @SerialName("uploaded") UPLOADED,
        @SerialName("tooLarge") TOO_LARGE,
    }

    val isSample: Boolean get() = sample == true
    val settled: Boolean get() = upload == Upload.UPLOADED || upload == Upload.DECLINED || upload == Upload.TOO_LARGE
    val measurementsShared: Boolean get() = sharedAt != null && measurementsDeletionRequested != true
    val recordingShared: Boolean get() = upload == Upload.UPLOADED && recordingDeletionRequested != true

    /** Where the model heard the ride start and end, with the short station names. */
    val place: String
        get() {
            val named = stops.mapNotNull { it.station }  // (a stop not at a station has none)
            val origin = named.firstOrNull()?.let(::stationShortName) ?: return if (isSample) "Sample ride" else "Unknown ride"
            val destination = if (named.size > 1) stationShortName(named.last()) else null
            val sure = (stationConfidence ?: 0.0) > 0.9
            return (if (isSample) "Sample: " else "") + origin + (destination?.let { " → $it" } ?: "") + if (sure) "" else " (unsure)"
        }

    /** The day, as `day` writes it (none if the id isn't a date), then [place]. */
    fun title(day: (Date) -> String): String = (RecordingID.date(id)?.let { day(it) + " · " } ?: "") + place

    /** The body of PUT /v1/measurements/<id>. */
    fun apiBody(): JsonObject = buildJsonObject {
        put("started_unix_s", started.json())
        put("ended_unix_s", ended.json())
        put("app_version", appVersion?.let(::JsonPrimitive) ?: JsonNull)
        put("train", train?.let {
            buildJsonObject {
                put("trip_number", it.trip?.let(::JsonPrimitive) ?: JsonNull)
                put("car_number", it.car?.let(::JsonPrimitive) ?: JsonNull)
                put("car_position", it.position)
                put("car_end", it.end ?: "unspecified")
            }
        } ?: JsonNull)
        put("direction", direction?.let(::JsonPrimitive) ?: JsonNull)
        put("station_confidence", stationConfidence.json())
        put("stops", buildJsonArray {
            stops.forEach { s ->
                add(buildJsonObject {
                    put("station", s.station?.let(::JsonPrimitive) ?: JsonNull)
                    put("doors_opened_unix_s", s.doorsOpened.json())
                    put("doors_closed_unix_s", s.doorsClosed.json())
                })
            }
        })
    }

    companion object {
        private val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }

        fun encodeList(rides: List<Ride>): String = json.encodeToString(ListSerializer(serializer()), rides)
        fun decodeList(text: String): List<Ride> = json.decodeFromString(ListSerializer(serializer()), text)

        /** From what the server has (GET /v1/measurements), for a ride that isn't on the phone. */
        fun fromServer(id: String, m: JsonObject): Ride {
            val ended = m.num("ended_unix_s")
            return Ride(
                id = id,
                started = m.num("started_unix_s"),
                ended = ended,
                stoppedProperly = ended != null,
                appVersion = (m["app_version"] as? JsonPrimitive)?.contentOrNull(),
                train = (m["train"] as? JsonObject)?.let(Train::from),
                direction = (m["direction"] as? JsonPrimitive)?.contentOrNull(),
                stationConfidence = m.num("station_confidence"),
                stops = ((m["stops"] as? JsonArray) ?: JsonArray(emptyList())).mapNotNull { e ->
                    val s = e as? JsonObject ?: return@mapNotNull null
                    Stop(
                        station = (s["station"] as? JsonPrimitive)?.contentOrNull(),
                        firstStationary = s.num("first_stationary_unix_s"),
                        lastStationary = s.num("last_stationary_unix_s"),
                        doorsOpened = s.num("doors_opened_unix_s"),
                        doorsClosed = s.num("doors_closed_unix_s"),
                        scheduledDeparture = s.num("scheduled_departure_unix_s"),
                    )
                },
            )
        }

        /**
         * From a recording's meta.json, with its times converted from uptime to clock time
         * (docs/recorder.md, "Timestamps").
         */
        fun read(dir: File, id: String): Ride {
            val meta = try {
                Json.parseToJsonElement(File(dir, "meta.json").readText()).jsonObject
            } catch (_: Exception) {
                return Ride(id)
            }
            val startUptime = meta.num("started_uptime_s")
            val startUnix = meta.num("started_unix_s")
            val offset = ntpOffset(dir) ?: (if (startUnix != null && startUptime != null) startUnix - startUptime else null)
                ?: return Ride(id)
            val unix = { uptime: Double -> uptime + offset }
            var direction: String? = null
            var confidence: Double? = null
            var stops = emptyList<Stop>()
            var trip: SavedTrip? = null
            (meta["inferred"] as? JsonObject)?.let { inferred ->
                direction = (inferred["direction"] as? JsonPrimitive)?.contentOrNull()
                confidence = inferred.num("station_confidence")
                stops = ((inferred["stops"] as? JsonArray) ?: JsonArray(emptyList())).mapNotNull { e ->
                    val s = e as? JsonObject ?: return@mapNotNull null
                    Stop(
                        station = (s["station"] as? JsonPrimitive)?.contentOrNull(),
                        firstStationary = s.num("stopped_uptime_s")?.let(unix),
                        lastStationary = s.num("left_uptime_s")?.let(unix),
                        doorsOpened = s.num("doors_opened_uptime_s")?.let(unix),
                        doorsClosed = s.num("doors_closed_uptime_s")?.let(unix),
                        scheduledDeparture = s.num("scheduled_departure_unix_s"),
                    )
                }
                (inferred["trip"] as? JsonObject)?.let { t ->
                    val status = (t["status"] as? JsonPrimitive)?.contentOrNull()
                    val name = (t["name"] as? JsonPrimitive)?.contentOrNull()
                    if (status != null && Belief.Trip.from(status, name) != null) trip = SavedTrip(status, name)
                }
            }
            return Ride(
                id = id,
                started = startUptime?.let(unix),
                ended = meta.num("ended_uptime_s")?.let(unix),
                stoppedProperly = (meta["complete"] as? JsonPrimitive)?.booleanOrNull ?: false,
                appVersion = (meta["app_version"] as? JsonPrimitive)?.contentOrNull(),
                sample = if ((meta["sample"] as? JsonPrimitive)?.booleanOrNull == true) true else null,
                train = (meta["ride"] as? JsonObject)?.let(Train::from),
                direction = direction,
                stationConfidence = confidence,
                stops = stops,
                inferredTrip = trip,
            )
        }

        /** true unix time − uptime, from the NTP exchange in clock.csv with the smallest round trip. */
        fun ntpOffset(dir: File): Double? {
            val text = try { File(dir, "clock.csv").readText() } catch (_: Exception) { return null }
            var best: Pair<Double, Double>? = null  // round trip, offset
            for (line in text.split("\n").drop(1)) {
                val f = line.split(",").map { it.toDoubleOrNull() }
                if (f.size < 4) continue
                val uptime = f[0] ?: continue
                val unix = f[1] ?: continue
                val ntp = f[2] ?: continue
                val roundTrip = f[3] ?: continue
                if (best == null || roundTrip < best.first) best = roundTrip to (unix + ntp - uptime)
            }
            return best?.second
        }
    }
}

/** How many recordings to keep on the phone (Settings). */
enum class KeepRecordings(val raw: String, val label: String, val count: Int?) {
    NONE("none", "None", 0),
    LAST3("last3", "Last 3", 3),
    ALL("all", "All", null);

    companion object {
        fun of(raw: String?) = entries.firstOrNull { it.raw == raw } ?: LAST3
    }
}

/**
 * Which car and where in it, and the trip if the rider overrode the one the model infers, as
 * typed in. Saved in meta.json; the model doesn't look at it (the stops card shows the trip
 * override in place of the inferred trip).
 */
data class RideInfo(
    val trip: Int? = null,
    val car: Int? = null,
    val position: Position = Position.UNSPECIFIED,
    val end: End = End.UNSPECIFIED,
) {
    enum class Position(val raw: String) { UNSPECIFIED("unspecified"), UPPER("upper"), LOWER("lower"), VESTIBULE("vestibule") }

    /** Which end of the car, along the line. `label`: null for unspecified. */
    enum class End(val raw: String, val label: String?) {
        UNSPECIFIED("unspecified", null), NORTH("north", "Northern side"), MIDDLE("middle", "Middle"), SOUTH("south", "Southern side");

        companion object {
            fun of(raw: String?) = entries.firstOrNull { it.raw == raw }
        }
    }

    /** null when nothing is set. */
    val orNull: RideInfo? get() = if (this == RideInfo()) null else this

    companion object {
        /**
         * How the timetable's trip numbers start: 1 local (weekdays), 4 limited, 5 express,
         * 6 local (weekends); and 3 and 9, which the iOS app allows too. The iOS app has
         * "13569", which refuses limited trains, though the timetable has them. Not 8: South
         * County trains are outside the project.
         */
        private const val TRIP_FIRST_DIGITS = "134569"

        private fun digits(text: String) = text.isNotEmpty() && text.all { it in '0'..'9' }

        /** What's wrong with a typed trip number, or null. */
        fun tripProblem(trip: String): String? =
            if (!digits(trip) || trip.length != 3 || trip[0] !in TRIP_FIRST_DIGITS) "A trip number has 3 digits and starts with 1, 3, 4, 5, 6 or 9." else null

        /**
         * What's wrong with a typed car number, or null. Deliberately loose: the exact set of car
         * numbers changes with the fleet.
         */
        fun carProblem(car: String): String? =
            if (!digits(car) || (car.length != 3 && car.length != 4) || car[0] != '3') "A car number has 3 or 4 digits and starts with 3." else null
    }
}

private fun Double?.json(): JsonElement = this?.let(::JsonPrimitive) ?: JsonNull
private fun JsonObject.num(key: String): Double? = (this[key] as? JsonPrimitive)?.doubleOrNull
private fun JsonPrimitive.contentOrNull(): String? = if (this is JsonNull) null else content

/** The names that don't fit on a small screen, shortened. */
fun stationShortName(name: String): String = when (name) {
    "San Francisco 4th & King Street" -> "San Francisco"
    "South San Francisco" -> "South SF"
    "California Avenue" -> "California Ave"
    "San Jose Diridon" -> "San Jose"
    else -> name
}

/** The most an upload may be, all its files together (the server enforces it too). */
const val MAX_UPLOAD_BYTES = 200_000_000L
