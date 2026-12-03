import {
  AlertTriangle,
  CheckCircle2,
  Loader2,
  Play,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { PredictResponse, VerifyResponse } from "../types";

interface SafetyHudProps {
  prediction: PredictResponse | null;
  verification: VerifyResponse | null;
  verifying: boolean;
  autoVerify: boolean;
  yieldStrengthMpa: number;
  onToggleAutoVerify: () => void;
  onManualVerify: () => void;
}

export function SafetyHud({
  prediction,
  verification,
  verifying,
  autoVerify,
  yieldStrengthMpa,
  onToggleAutoVerify,
  onManualVerify,
}: SafetyHudProps) {
  if (!prediction) {
    return (
      <aside className="w-[360px] shrink-0 bg-[#1D2432] border-l border-[#2C364A] p-4 flex items-center justify-center text-xs text-[#8E9BAE]">
        Waiting for initial surrogate prediction...
      </aside>
    );
  }

  // Ruler scale dynamically accommodates large OOD peaks while keeping Yield clear
  const maxValOnRuler = Math.max(
    360,
    prediction.conformal_upper_mpa * 1.12,
    verification ? verification.true_peak_mpa * 1.12 : 0
  );
  const toPct = (v: number) => Math.max(0, Math.min(100, (v / maxValOnRuler) * 100));

  const yieldPct = toPct(yieldStrengthMpa);
  const pointPct = toPct(prediction.point_peak_mpa);
  const upperPct = toPct(prediction.conformal_upper_mpa);
  const feaPct = verification ? toPct(verification.true_peak_mpa) : null;

  const isEscalated = prediction.should_escalate;
  const uncalMissedFailure =
    verification !== null &&
    verification.is_unsafe &&
    prediction.uncalibrated_verdict === "safe";

  return (
    <aside className="w-[360px] shrink-0 bg-[#1D2432] border-l border-[#2C364A] flex flex-col overflow-y-auto">
      {/* Section 1: Calibrated Stress Horizon Ruler */}
      <div className="p-4 border-b border-[#2C364A]">
        <div className="flex items-center justify-between mb-1">
          <h2 className="text-sm font-semibold text-[#EDF2F7]">
            Calibrated stress horizon
          </h2>
          <span className="text-xs font-mono-num text-[#8E9BAE]">
            Yield {yieldStrengthMpa} MPa
          </span>
        </div>
        <p className="text-xs text-[#8E9BAE] mb-4">
          Point prediction and conformal upper bound against material yield strength.
        </p>

        {/* Horizontal Metrology Ruler */}
        <div className="bg-[#141923] border border-[#2C364A] rounded p-3">
          <div className="relative h-12 mt-2 mb-3">
            {/* Base track */}
            <div className="absolute top-5 inset-x-0 h-2 bg-[#232D3F] rounded-xs" />

            {/* Unsafe zone shading right of Yield */}
            <div
              className="absolute top-5 h-2 bg-[#EF4444]/20 rounded-r-xs"
              style={{ left: `${yieldPct}%`, right: 0 }}
            />

            {/* Conformal Uncertainty Interval Span [point_peak -> conformal_upper] */}
            <div
              className={`absolute top-4 h-4 rounded-xs transition-all duration-100 ${
                isEscalated
                  ? "bg-[#F59E0B]/35 border border-[#F59E0B]"
                  : "bg-[#3B82F6]/35 border border-[#3B82F6]"
              }`}
              style={{
                left: `${pointPct}%`,
                width: `${Math.max(1.5, upperPct - pointPct)}%`,
              }}
              title={`Conformal interval: ${prediction.point_peak_mpa} to ${prediction.conformal_upper_mpa} MPa`}
            />

            {/* Yield Strength vertical threshold line */}
            <div
              className="absolute top-0 bottom-0 w-0.5 bg-[#EF4444] z-10"
              style={{ left: `${yieldPct}%` }}
            >
              <span className="absolute -top-4 -translate-x-1/2 text-[10px] font-mono-num text-[#FCA5A5] whitespace-nowrap">
                {yieldStrengthMpa}
              </span>
            </div>

            {/* Surrogate Point Estimate marker */}
            <div
              className="absolute top-3.5 w-2.5 h-5 -ml-1.25 rounded-xs bg-[#EDF2F7] border border-[#0F141C] z-20 transition-all duration-100"
              style={{ left: `${pointPct}%` }}
              title={`Point estimate: ${prediction.point_peak_mpa} MPa`}
            />

            {/* Ground-truth FEA Diamond marker when verified */}
            {feaPct !== null && (
              <div
                className="absolute top-4 w-3 h-3 -ml-1.5 rotate-45 bg-[#22C55E] border border-[#0F141C] z-30"
                style={{ left: `${feaPct}%` }}
                title={`FEA ground truth: ${verification?.true_peak_mpa} MPa`}
              />
            )}
          </div>

          <div className="flex justify-between text-[10px] font-mono-num text-[#8E9BAE]">
            <span>0 MPa</span>
            <span>{Math.round(maxValOnRuler * 0.5)} MPa</span>
            <span>{Math.round(maxValOnRuler)} MPa</span>
          </div>
        </div>

        {/* Numeric Readout Grid */}
        <div className="grid grid-cols-2 gap-2 mt-3">
          <div className="bg-[#141923] border border-[#2C364A] rounded p-2.5">
            <div className="text-[11px] text-[#8E9BAE]">Surrogate peak</div>
            <div className="text-base font-mono-num font-semibold text-[#EDF2F7] mt-0.5">
              {prediction.point_peak_mpa.toFixed(1)}{" "}
              <span className="text-xs font-normal text-[#8E9BAE]">MPa</span>
            </div>
          </div>
          <div className="bg-[#141923] border border-[#2C364A] rounded p-2.5">
            <div className="text-[11px] text-[#8E9BAE]">Conformal upper bound</div>
            <div
              className={`text-base font-mono-num font-semibold mt-0.5 ${
                prediction.conformal_upper_mpa >= yieldStrengthMpa
                  ? "text-[#F59E0B]"
                  : "text-[#EDF2F7]"
              }`}
            >
              {prediction.conformal_upper_mpa.toFixed(1)}{" "}
              <span className="text-xs font-normal text-[#8E9BAE]">MPa</span>
            </div>
          </div>
          <div className="bg-[#141923] border border-[#2C364A] rounded p-2.5">
            <div className="text-[11px] text-[#8E9BAE]">Uncertainty width</div>
            <div
              className={`text-sm font-mono-num font-medium mt-0.5 ${
                prediction.uncertainty_width_mpa > prediction.ood_width_threshold_mpa
                  ? "text-[#F59E0B]"
                  : "text-[#CBD5E1]"
              }`}
            >
              +{prediction.uncertainty_width_mpa.toFixed(1)} MPa
            </div>
            <div className="text-[10px] font-mono-num text-[#8E9BAE]">
              OOD gate {prediction.ood_width_threshold_mpa.toFixed(1)} MPa
            </div>
          </div>
          <div className="bg-[#141923] border border-[#2C364A] rounded p-2.5">
            <div className="text-[11px] text-[#8E9BAE]">Ensemble raw spread</div>
            <div className="text-sm font-mono-num font-medium text-[#CBD5E1] mt-0.5">
              {prediction.raw_uncertainty_mpa.toFixed(2)} MPa
            </div>
            <div className="text-[10px] font-mono-num text-[#8E9BAE]">
              5-model GNN std
            </div>
          </div>
        </div>
      </div>

      {/* Section 2: Uncalibrated Surrogate vs MorphCheck Verdict Split */}
      <div className="p-4 border-b border-[#2C364A] space-y-3">
        <h2 className="text-sm font-semibold text-[#EDF2F7]">Safety gate comparison</h2>

        {/* Uncalibrated Baseline Box */}
        <div
          className={`rounded border p-3 ${
            uncalMissedFailure
              ? "bg-[#EF4444]/12 border-[#EF4444]"
              : "bg-[#141923] border-[#2C364A]"
          }`}
        >
          <div className="flex items-center justify-between mb-1">
            <span className="text-xs font-semibold text-[#EDF2F7]">
              Uncalibrated neural surrogate
            </span>
            <span
              className={`text-[11px] font-medium px-2 py-0.5 rounded-xs ${
                prediction.uncalibrated_verdict === "safe"
                  ? "bg-[#22C55E]/15 text-[#86EFAC]"
                  : "bg-[#EF4444]/20 text-[#FCA5A5]"
              }`}
            >
              {prediction.uncalibrated_verdict === "safe" ? "Approved safe" : "Flagged unsafe"}
            </span>
          </div>
          <div className="text-xs text-[#8E9BAE] flex items-center justify-between">
            <span>Single GNN peak estimate</span>
            <span className="font-mono-num text-[#EDF2F7]">
              {prediction.uncalibrated_peak_mpa.toFixed(1)} MPa
            </span>
          </div>
          {uncalMissedFailure && (
            <div className="mt-2 pt-2 border-t border-[#EF4444]/40 flex items-start gap-2 text-xs text-[#FCA5A5]">
              <ShieldAlert className="w-4 h-4 shrink-0 text-[#EF4444] mt-0.5" />
              <span>
                Unsafe false negative: single surrogate approved an unsafe design (true FEA{" "}
                <strong className="font-mono-num text-[#EDF2F7]">
                  {verification.true_peak_mpa.toFixed(1)} MPa
                </strong>
                ).
              </span>
            </div>
          )}
        </div>

        {/* MorphCheck Conformal + Solver Escalation Box */}
        <div
          className={`rounded border p-3 ${
            !isEscalated
              ? "bg-[#3B82F6]/10 border-[#3B82F6]/60"
              : verification?.is_unsafe
                ? "bg-[#F59E0B]/12 border-[#F59E0B]"
                : "bg-[#F59E0B]/10 border-[#F59E0B]/70"
          }`}
        >
          <div className="flex items-center justify-between mb-1">
            <span className="text-xs font-semibold text-[#EDF2F7]">
              MorphCheck conformal gate
            </span>
            {!isEscalated ? (
              <span className="text-[11px] font-medium px-2 py-0.5 rounded-xs bg-[#3B82F6]/20 text-[#93C5FD] inline-flex items-center gap-1">
                <ShieldCheck className="w-3 h-3" />
                Verified fast
              </span>
            ) : (
              <span className="text-[11px] font-medium px-2 py-0.5 rounded-xs bg-[#F59E0B]/20 text-[#FCD34D] inline-flex items-center gap-1">
                <AlertTriangle className="w-3 h-3" />
                Solver escalation
              </span>
            )}
          </div>

          {!isEscalated ? (
            <p className="text-xs text-[#CBD5E1] leading-relaxed">
              Conformal upper bound stays below yield strength and within the calibrated
              uncertainty envelope. No FEA call required.
            </p>
          ) : (
            <div className="space-y-2">
              <div className="flex flex-wrap gap-1.5">
                {prediction.escalation_reasons.includes("yield_bound_crossed") && (
                  <span className="text-[11px] bg-[#141923] border border-[#F59E0B]/50 text-[#FCD34D] px-2 py-0.5 rounded-xs">
                    Conformal upper bound ≥ yield
                  </span>
                )}
                {prediction.escalation_reasons.includes("ood_uncertainty_exceeded") && (
                  <span className="text-[11px] bg-[#141923] border border-[#F59E0B]/50 text-[#FCD34D] px-2 py-0.5 rounded-xs">
                    OOD uncertainty width exceeded
                  </span>
                )}
              </div>

              {verifying && (
                <div className="flex items-center gap-2 text-xs text-[#FCD34D] pt-1">
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  <span>Solving ground-truth 3D FEA with scikit-fem...</span>
                </div>
              )}

              {!verifying && verification && (
                <div className="pt-2 border-t border-[#F59E0B]/35 space-y-1 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-[#CBD5E1]">Ground-truth FEA peak</span>
                    <span
                      className={`font-mono-num font-semibold ${
                        verification.is_unsafe ? "text-[#FCA5A5]" : "text-[#86EFAC]"
                      }`}
                    >
                      {verification.true_peak_mpa.toFixed(1)} MPa (
                      {verification.is_unsafe ? "Unsafe design" : "Safe"})
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-[#8E9BAE]">
                    <span>Solver ({verification.solver_backend})</span>
                    <span className="font-mono-num">
                      {verification.solve_time_ms.toFixed(0)} ms
                    </span>
                  </div>
                  {verification.prevented_false_negative && (
                    <div className="mt-1.5 bg-[#22C55E]/15 border border-[#22C55E]/50 text-[#86EFAC] rounded px-2.5 py-1.5 flex items-center gap-1.5 font-medium">
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                      <span>Unsafe false negative prevented</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Section 3: Solver Controls */}
      <div className="p-4 space-y-3">
        <label className="flex items-center justify-between text-xs cursor-pointer">
          <span className="text-[#CBD5E1]">Auto-verify with FEA on escalation</span>
          <input
            type="checkbox"
            checked={autoVerify}
            onChange={onToggleAutoVerify}
            className="accent-[#F59E0B] w-3.5 h-3.5"
          />
        </label>

        <button
          type="button"
          onClick={onManualVerify}
          disabled={verifying}
          className="w-full py-2 px-3 rounded text-xs font-medium bg-[#141923] hover:bg-[#232D3F] border border-[#2C364A] text-[#EDF2F7] flex items-center justify-center gap-2 transition-colors disabled:opacity-50 cursor-pointer"
        >
          {verifying ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Play className="w-3.5 h-3.5 text-[#3B82F6]" />
          )}
          <span>{verifying ? "Running FEA verification..." : "Run ground-truth FEA check"}</span>
        </button>
      </div>
    </aside>
  );
}
