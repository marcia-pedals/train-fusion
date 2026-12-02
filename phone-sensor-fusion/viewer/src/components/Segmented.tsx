// A row of buttons, one of them pressed: a choice among a few options.
export default function Segmented<T extends string>({options, value, onChange}: {options: readonly T[]; value: T; onChange: (v: T) => void}) {
  return (
    <div className="segmented" role="group">
      {options.map((o) => (
        <button key={o} aria-pressed={o === value} onClick={() => onChange(o)}>{o}</button>
      ))}
    </div>
  );
}
