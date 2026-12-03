import { Layers, RotateCcw } from "lucide-react";
import {
  BracketParams,
  FieldDisplayMode,
  PresetItem,
  SliderSpec,
} from "../types";

interface ParamSlidersProps {
  sliders: SliderSpec[];
  presets: PresetItem[];
  params: BracketParams;
  activePresetId: string | null;
  displayMode: FieldDisplayMode;
  hasVerification: boolean;
  showWireframe: boolean;
  exaggerateDeformation: boolean;
  onChangeParam: (key: keyof BracketParams, value: number) => void;
  onSelectPreset: (preset: PresetItem) => void;
  onDisplayModeChange: (mode: FieldDisplayMode) => void;
  onToggleWireframe: () => void;
  onToggleDeformation: () => void;
  onReset: () => void;
}

export function ParamSliders({
  sliders,
  presets,
  params,
  activePresetId,
  displayMode,
  hasVerification,
  showWireframe,
  exaggerateDeformation,
  onChangeParam,
  onSelectPreset,
  onDisplayModeChange,
  onToggleWireframe,
  onToggleDeformation,
  onReset,
}: ParamSlidersProps) {
  return (
    <aside className="w-[310px] shrink-0 bg-[#1D2432] border-r border-[#2C364A] flex flex-col overflow-y-auto">
      {/* Stage Presets */}
      <div className="p-4 border-b border-[#2C364A]">
        <div className="flex items-center justify-between mb-2.5">
          <h2 className="text-sm font-semibold text-[#EDF2F7]">Bracket presets</h2>
          <button
            type="button"
            onClick={onReset}
            className="text-xs text-[#8E9BAE] hover:text-[#EDF2F7] flex items-center gap-1 cursor-pointer"
            title="Reset to nominal parameters"
          >
            <RotateCcw className="w-3 h-3" />
            Reset
          </button>
        </div>

        <div className="space-y-1.5">
          {presets.map((preset) => {
            const isActive = activePresetId === preset.id;
            const isOodPreset = preset.id === "ood_thin_wall";
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => onSelectPreset(preset)}
                className={`w-full text-left px-3 py-2 rounded border transition-colors cursor-pointer ${
                  isActive
                    ? isOodPreset
                      ? "bg-[#F59E0B]/12 border-[#F59E0B]/70 text-[#EDF2F7]"
                      : "bg-[#3B82F6]/15 border-[#3B82F6] text-[#EDF2F7]"
                    : "bg-[#141923] border-[#2C364A] hover:border-[#475569] text-[#EDF2F7]"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium">{preset.label}</span>
                  {isOodPreset && (
                    <span className="text-[11px] font-mono-num text-[#F59E0B]">OOD</span>
                  )}
                </div>
                <p className="text-[11px] text-[#8E9BAE] mt-0.5 leading-snug">
                  {preset.description}
                </p>
              </button>
            );
          })}
        </div>
      </div>

      {/* Parametric Sliders with In-Distribution vs OOD Track Zones */}
      <div className="p-4 border-b border-[#2C364A] flex-1">
        <div className="flex items-center justify-between mb-1">
          <h2 className="text-sm font-semibold text-[#EDF2F7]">Geometry and load</h2>
        </div>
        <div className="flex items-center gap-3 text-[11px] text-[#8E9BAE] mb-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2 rounded-xs bg-[#3B82F6]/45 border border-[#3B82F6]" />
            Trained range
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2 rounded-xs ood-hatch border border-[#F59E0B]/60" />
            Extrapolation
          </span>
        </div>

        <div className="space-y-4">
          {sliders.map((spec) => {
            const val = params[spec.key];
            const isOod = val < spec.id_min || val > spec.id_max;
            const span = spec.ui_max - spec.ui_min;
            const idLeftPct = ((spec.id_min - spec.ui_min) / span) * 100;
            const idWidthPct = ((spec.id_max - spec.id_min) / span) * 100;

            return (
              <div key={spec.key}>
                <div className="flex items-baseline justify-between mb-1.5">
                  <label
                    htmlFor={`slider-${spec.key}`}
                    className="text-xs font-medium text-[#EDF2F7] flex items-center gap-1.5"
                  >
                    {spec.label}
                    {isOod && (
                      <span className="text-[10px] font-mono-num px-1.5 py-0.5 rounded-xs bg-[#F59E0B]/15 text-[#F59E0B] border border-[#F59E0B]/40">
                        Out of bounds
                      </span>
                    )}
                  </label>
                  <span
                    className={`text-xs font-mono-num font-medium ${
                      isOod ? "text-[#F59E0B]" : "text-[#EDF2F7]"
                    }`}
                  >
                    {spec.step >= 1 ? val.toFixed(0) : val.toFixed(1)} {spec.unit}
                  </span>
                </div>

                {/* Custom visual track encoding ID vs OOD ranges */}
                <div className="relative h-5 flex items-center">
                  <div className="absolute inset-x-0 h-2.5 rounded-xs overflow-hidden bg-[#141923] border border-[#2C364A] pointer-events-none">
                    {/* Left OOD zone */}
                    <div
                      className="absolute top-0 bottom-0 left-0 ood-hatch border-r border-[#F59E0B]/50"
                      style={{ width: `${idLeftPct}%` }}
                    />
                    {/* Center In-Distribution trained band */}
                    <div
                      className="absolute top-0 bottom-0 bg-[#3B82F6]/30"
                      style={{ left: `${idLeftPct}%`, width: `${idWidthPct}%` }}
                    />
                    {/* Right OOD zone */}
                    <div
                      className="absolute top-0 bottom-0 right-0 ood-hatch border-l border-[#F59E0B]/50"
                      style={{ left: `${idLeftPct + idWidthPct}%` }}
                    />
                  </div>

                  <input
                    id={`slider-${spec.key}`}
                    type="range"
                    min={spec.ui_min}
                    max={spec.ui_max}
                    step={spec.step}
                    value={val}
                    onChange={(e) => onChangeParam(spec.key, parseFloat(e.target.value))}
                    className={`metrology-slider ${isOod ? "is-ood" : ""}`}
                  />
                </div>

                <div className="flex justify-between text-[10px] font-mono-num text-[#8E9BAE] mt-0.5">
                  <span>{spec.ui_min}</span>
                  <span className="text-[#93C5FD]/80">
                    ID {spec.id_min}–{spec.id_max} {spec.unit}
                  </span>
                  <span>{spec.ui_max}</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Viewport Display Controls */}
      <div className="p-4">
        <div className="flex items-center gap-1.5 mb-2.5">
          <Layers className="w-3.5 h-3.5 text-[#8E9BAE]" />
          <h2 className="text-sm font-semibold text-[#EDF2F7]">Viewport display</h2>
        </div>

        <div className="grid grid-cols-3 gap-1 mb-3 bg-[#141923] p-1 rounded border border-[#2C364A]">
          {(
            [
              { id: "stress", label: "Stress" },
              { id: "uncertainty", label: "Uncertainty" },
              { id: "fea", label: "FEA truth" },
            ] as const
          ).map((tab) => {
            const disabled = tab.id === "fea" && !hasVerification;
            const active = displayMode === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                disabled={disabled}
                onClick={() => onDisplayModeChange(tab.id)}
                className={`text-xs py-1.5 rounded-xs transition-colors ${
                  active
                    ? "bg-[#3B82F6] text-white font-medium"
                    : disabled
                      ? "text-[#475569] cursor-not-allowed"
                      : "text-[#8E9BAE] hover:text-[#EDF2F7] cursor-pointer"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <div className="space-y-2 text-xs">
          <label className="flex items-center justify-between cursor-pointer">
            <span className="text-[#CBD5E1]">Show tetrahedral mesh wireframe</span>
            <input
              type="checkbox"
              checked={showWireframe}
              onChange={onToggleWireframe}
              className="accent-[#3B82F6] w-3.5 h-3.5"
            />
          </label>
          <label className="flex items-center justify-between cursor-pointer">
            <span className="text-[#CBD5E1]">Exaggerate deflection (18x)</span>
            <input
              type="checkbox"
              checked={exaggerateDeformation}
              onChange={onToggleDeformation}
              className="accent-[#3B82F6] w-3.5 h-3.5"
            />
          </label>
        </div>
      </div>
    </aside>
  );
}
