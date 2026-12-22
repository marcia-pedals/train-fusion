package io.github.marcia_pedals.trainfusion.core

import io.github.marcia_pedals.trainfusion.core.inference.Model
import io.github.marcia_pedals.trainfusion.core.inference.Schedule
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.File
import java.time.LocalDate
import java.time.LocalTime
import java.time.ZoneId
import java.time.ZonedDateTime

/** Schedule.trip(named:) against the timetable the app is built with (gtfs.json). */
class ScheduleTest {
    private val root = File(System.getProperty("repo.root"))
    private val model = Model.load(File(root, "ios/TrainRecorder/model.json"))
    private val schedule = Schedule.load(File(root, "ios/TrainRecorder/gtfs.json"))
    private val zone = ZoneId.of("America/Los_Angeles")

    @Test
    fun findsATripOnItsServiceDayAsTheTimetableHasIt() {
        // a day one of the feed's services runs, and one of its trips
        val service = schedule.calendar.first { it.days.any { d -> d } }
        var day = LocalDate.parse(service.start)
        while (!service.days[day.dayOfWeek.value - 1]) day = day.plusDays(1)
        val trip = schedule.trips.first { it.service == service.service }
        // during the trip: the timetable's own trip of that name agrees
        val origin = ZonedDateTime.of(day, LocalTime.NOON, zone).toEpochSecond() - 12.0 * 3600
        val during = origin + trip.start + 60
        val found = schedule.trip(trip.name, during, model)
        assertNotNull(found)
        val (stops, departures) = found!!
        assertEquals(trip.stops, stops)
        val listed = schedule.timetable(during, model).trips.first { it.name == trip.name }
        assertArrayEquals(listed.departures, departures.toDoubleArray(), 1e-9)
        // all day, not only while it runs
        assertNotNull(schedule.trip(trip.name, origin + 6 * 3600, model))
        // no trip of a name the feed doesn't have
        assertNull(schedule.trip("999", during, model))
    }
}
