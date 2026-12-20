import type {SpeedUnit} from "./api";

interface SettingsViewProps {
  speedUnit: SpeedUnit;
  saving: boolean;
  error: string | null;
  onChangeSpeedUnit: (unit: SpeedUnit) => void;
}

export function SettingsView({
  speedUnit,
  saving,
  error,
  onChangeSpeedUnit,
}: SettingsViewProps) {
  return (
    <section className="catalog">
      <div className="catalog-bar">
        <div className="catalog-heading">
          <h1>SETTINGS</h1>
        </div>
      </div>

      {error && (
        <div className="notice notice-error" role="alert">
          {error}
        </div>
      )}

      <div className="settings-list">
        <div className="settings-row">
          <div className="settings-label">
            <span className="settings-name">Speed units</span>
          </div>
          <div className="settings-control">
            <div className="unit-toggle" role="group" aria-label="Speed units">
              <button
                type="button"
                className={speedUnit === "mph" ? "unit-btn unit-btn-active" : "unit-btn"}
                aria-pressed={speedUnit === "mph"}
                disabled={saving}
                onClick={() => onChangeSpeedUnit("mph")}
              >
                mph
              </button>
              <button
                type="button"
                className={speedUnit === "kmh" ? "unit-btn unit-btn-active" : "unit-btn"}
                aria-pressed={speedUnit === "kmh"}
                disabled={saving}
                onClick={() => onChangeSpeedUnit("kmh")}
              >
                km/h
              </button>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
