package api

import (
	"os"
	"strconv"
)

// Settings are loaded from environment variables (set on the Cloud Run service by infra/api.tf).
type Settings struct {
	Project                string
	RecordingsBucket       string
	MaxUploadBytes         int64
	MaxPosteriorBytes      int64
	AnonUploadsPerDay      int
	UserUploadsPerDay      int
	SignupsPerDay          int
	AnonMeasurementsPerDay int
	UserMeasurementsPerDay int
	AnonPosteriorsPerDay   int
	UserPosteriorsPerDay   int
	ContactEmail           string
}

// DefaultSettings returns the baseline defaults matching config.py.
func DefaultSettings() Settings {
	return Settings{
		Project:                "train-fusion",
		RecordingsBucket:       "train-fusion-recordings",
		MaxUploadBytes:         300_000_000,
		MaxPosteriorBytes:      25_000_000,
		AnonUploadsPerDay:      24,
		UserUploadsPerDay:      12,
		SignupsPerDay:          24,
		AnonMeasurementsPerDay: 500,
		UserMeasurementsPerDay: 50,
		AnonPosteriorsPerDay:   500,
		UserPosteriorsPerDay:   50,
		ContactEmail:           "",
	}
}

// SettingsFromEnv reads Settings from the process environment.
func SettingsFromEnv() Settings {
	return SettingsFromLookup(os.LookupEnv)
}

// SettingsFromLookup reads Settings from an arbitrary lookup function (for tests).
func SettingsFromLookup(lookup func(string) (string, bool)) Settings {
	s := DefaultSettings()
	getStr := func(name, def string) string {
		if v, ok := lookup(name); ok && v != "" {
			return v
		}
		return def
	}
	getInt := func(name string, def int) int {
		if v, ok := lookup(name); ok && v != "" {
			if n, err := strconv.Atoi(v); err == nil {
				return n
			}
		}
		return def
	}
	getInt64 := func(name string, def int64) int64 {
		if v, ok := lookup(name); ok && v != "" {
			if n, err := strconv.ParseInt(v, 10, 64); err == nil {
				return n
			}
		}
		return def
	}

	s.Project = getStr("GCP_PROJECT", s.Project)
	s.RecordingsBucket = getStr("RECORDINGS_BUCKET", s.RecordingsBucket)
	s.MaxUploadBytes = getInt64("MAX_UPLOAD_BYTES", s.MaxUploadBytes)
	s.MaxPosteriorBytes = getInt64("MAX_POSTERIOR_BYTES", s.MaxPosteriorBytes)
	s.AnonUploadsPerDay = getInt("ANON_UPLOADS_PER_DAY", s.AnonUploadsPerDay)
	s.UserUploadsPerDay = getInt("USER_UPLOADS_PER_DAY", s.UserUploadsPerDay)
	s.SignupsPerDay = getInt("SIGNUPS_PER_DAY", s.SignupsPerDay)
	s.AnonMeasurementsPerDay = getInt("ANON_MEASUREMENTS_PER_DAY", s.AnonMeasurementsPerDay)
	s.UserMeasurementsPerDay = getInt("USER_MEASUREMENTS_PER_DAY", s.UserMeasurementsPerDay)
	s.AnonPosteriorsPerDay = getInt("ANON_POSTERIORS_PER_DAY", s.AnonPosteriorsPerDay)
	s.UserPosteriorsPerDay = getInt("USER_POSTERIORS_PER_DAY", s.UserPosteriorsPerDay)
	s.ContactEmail = getStr("CONTACT_EMAIL", s.ContactEmail)
	return s
}
