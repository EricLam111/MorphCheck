import {
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Box } from "lucide-react";
import { BenchmarkReport, BracketParams } from "../types";

interface BenchmarkViewProps {
  report: BenchmarkReport | null;
  onInspectSample?: (params: BracketParams) => void;
}

export function BenchmarkView({ report, onInspectSample }: BenchmarkViewProps) {
  if (!report) {
    return (
      <div className="flex-1 flex items-center justify-center text-sm text-[#8E9BAE]">
        Benchmark report not loaded yet.
      </div>
    );
  }

  const { id_test, ood_test, yield_strength_mpa } = report;

  // Cap plotted display values at 1200 MPa so the Yield Strength region stays readable
  const oodPlotData = ood_test.samples.map((s) => ({
    ...s,
    true_plot: Math.min(s.true_peak_mpa, 1200),
    uncal_plot: Math.min(s.uncalibrated_pred_mpa, 1200),
    upper_plot: Math.min(s.conformal_upper_mpa, 1200),
  }));

  const missedPoints = oodPlotData.filter((s) => s.uncalibrated_false_negative);
  const caughtPoints = oodPlotData.filter((s) => !s.uncalibrated_false_negative);

  return (
    <div className="flex-1 overflow-y-auto p-6 bg-[#141923]">
      <div className="max-w-6xl mx-auto space-y-6">
        <div>
          <h1 className="text-xl font-semibold text-[#EDF2F7]">
            Offline benchmark and out-of-distribution safety report
          </h1>
          <p className="text-sm text-[#8E9BAE] mt-1">
            Evaluated on {id_test.count} held-out in-distribution designs and {ood_test.count}{" "}
            out-of-distribution stress-test designs against scikit-fem 3D linear elastic FEA.
          </p>
        </div>

        {/* Headline Benchmark Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <div className="bg-[#1D2432] border border-[#2C364A] rounded p-4">
            <div className="text-xs text-[#8E9BAE]">Surrogate speedup</div>
            <div className="text-2xl font-mono-num font-semibold text-[#3B82F6] mt-1">
              {report.speedup_factor}x
            </div>
            <div className="text-xs font-mono-num text-[#8E9BAE] mt-1">
              {report.mean_gnn_ms.toFixed(1)} ms GNN vs {report.mean_fea_ms.toFixed(0)} ms FEA
            </div>
          </div>

          <div className="bg-[#1D2432] border border-[#22C55E]/50 rounded p-4">
            <div className="text-xs text-[#8E9BAE]">MorphCheck unsafe false negatives</div>
            <div className="text-2xl font-mono-num font-semibold text-[#22C55E] mt-1">
              {ood_test.morphcheck_unsafe_false_negatives}
            </div>
            <div className="text-xs text-[#8E9BAE] mt-1">
              Out of {ood_test.unsafe_count} unsafe OOD designs
            </div>
          </div>

          <div className="bg-[#1D2432] border border-[#EF4444]/50 rounded p-4">
            <div className="text-xs text-[#8E9BAE]">Uncalibrated GNN false negatives</div>
            <div className="text-2xl font-mono-num font-semibold text-[#EF4444] mt-1">
              {ood_test.uncalibrated_unsafe_false_negatives}
            </div>
            <div className="text-xs text-[#8E9BAE] mt-1">
              Silent failures missed without conformal gate
            </div>
          </div>

          <div className="bg-[#1D2432] border border-[#2C364A] rounded p-4">
            <div className="text-xs text-[#8E9BAE]">In-distribution peak stress MAE</div>
            <div className="text-2xl font-mono-num font-semibold text-[#EDF2F7] mt-1">
              {id_test.peak_mae_mpa.toFixed(1)} MPa
            </div>
            <div className="text-xs font-mono-num text-[#8E9BAE] mt-1">
              R² {id_test.peak_r2.toFixed(3)} on {id_test.count} ID designs
            </div>
          </div>
        </div>

        {/* OOD Scatter Plot */}
        <div className="bg-[#1D2432] border border-[#2C364A] rounded p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
            <div>
              <h2 className="text-sm font-semibold text-[#EDF2F7]">
                OOD stress-test set: ground-truth FEA vs uncalibrated surrogate and conformal bound
              </h2>
              <p className="text-xs text-[#8E9BAE] mt-0.5">
                Red points in the lower-right quadrant are unsafe designs (true stress ≥{" "}
                {yield_strength_mpa} MPa) where the uncalibrated GNN hallucinated a safe prediction.
              </p>
            </div>
            <div className="text-xs font-mono-num text-[#8E9BAE]">
              q = {report.conformal.quantile_q} (cal n = {report.conformal.num_cal_samples})
            </div>
          </div>

          <div className="h-80 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 12, right: 20, bottom: 20, left: 10 }}>
                <CartesianGrid stroke="#2C364A" strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  dataKey="true_plot"
                  name="True FEA peak"
                  unit=" MPa"
                  stroke="#8E9BAE"
                  tick={{ fill: "#8E9BAE", fontSize: 11 }}
                  label={{
                    value: "Ground-truth FEA peak stress (MPa, capped at 1200)",
                    position: "bottom",
                    offset: 4,
                    fill: "#8E9BAE",
                    fontSize: 11,
                  }}
                />
                <YAxis
                  type="number"
                  dataKey="uncal_plot"
                  name="Predicted peak"
                  unit=" MPa"
                  stroke="#8E9BAE"
                  tick={{ fill: "#8E9BAE", fontSize: 11 }}
                  label={{
                    value: "Predicted / bound (MPa)",
                    angle: -90,
                    position: "insideLeft",
                    fill: "#8E9BAE",
                    fontSize: 11,
                  }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#141923",
                    borderColor: "#2C364A",
                    fontSize: "12px",
                    color: "#EDF2F7",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                <ReferenceLine
                  x={yield_strength_mpa}
                  stroke="#EF4444"
                  strokeDasharray="4 4"
                  label={{ value: "Yield 276", fill: "#FCA5A5", fontSize: 10, position: "top" }}
                />
                <ReferenceLine
                  y={yield_strength_mpa}
                  stroke="#EF4444"
                  strokeDasharray="4 4"
                />
                <Scatter
                  name="Uncalibrated GNN (correct)"
                  data={caughtPoints}
                  fill="#3B82F6"
                />
                <Scatter
                  name="Uncalibrated GNN (unsafe false negative)"
                  data={missedPoints}
                  fill="#EF4444"
                />
                <Scatter
                  name="MorphCheck conformal upper bound"
                  data={oodPlotData.map((d) => ({
                    true_plot: d.true_plot,
                    uncal_plot: d.upper_plot,
                  }))}
                  fill="#F59E0B"
                  shape="diamond"
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Summary Comparison Table */}
        <div className="bg-[#1D2432] border border-[#2C364A] rounded overflow-hidden">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#141923] border-b border-[#2C364A] text-[#8E9BAE]">
              <tr>
                <th className="py-2.5 px-4 font-medium">Evaluation split</th>
                <th className="py-2.5 px-4 font-medium">Designs</th>
                <th className="py-2.5 px-4 font-medium">Unsafe designs</th>
                <th className="py-2.5 px-4 font-medium">Uncalibrated FNs</th>
                <th className="py-2.5 px-4 font-medium">MorphCheck FNs</th>
                <th className="py-2.5 px-4 font-medium">Escalation rate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#2C364A] font-mono-num">
              <tr>
                <td className="py-2.5 px-4 font-sans text-[#EDF2F7]">In-distribution test</td>
                <td className="py-2.5 px-4">{id_test.count}</td>
                <td className="py-2.5 px-4">{id_test.unsafe_count}</td>
                <td className="py-2.5 px-4 text-[#FCA5A5]">
                  {id_test.uncalibrated_unsafe_false_negatives}
                </td>
                <td className="py-2.5 px-4 text-[#86EFAC]">
                  {id_test.morphcheck_unsafe_false_negatives}
                </td>
                <td className="py-2.5 px-4">{(id_test.escalation_rate * 100).toFixed(1)}%</td>
              </tr>
              <tr>
                <td className="py-2.5 px-4 font-sans text-[#EDF2F7]">OOD stress-test set</td>
                <td className="py-2.5 px-4">{ood_test.count}</td>
                <td className="py-2.5 px-4">{ood_test.unsafe_count}</td>
                <td className="py-2.5 px-4 text-[#EF4444] font-semibold">
                  {ood_test.uncalibrated_unsafe_false_negatives}
                </td>
                <td className="py-2.5 px-4 text-[#22C55E] font-semibold">
                  {ood_test.morphcheck_unsafe_false_negatives}
                </td>
                <td className="py-2.5 px-4">{(ood_test.escalation_rate * 100).toFixed(1)}%</td>
              </tr>
            </tbody>
          </table>
        </div>

        {/* Sampled Uncalibrated False Negatives Explorer */}
        {missedPoints.length > 0 && (
          <div className="bg-[#1D2432] border border-[#2C364A] rounded overflow-hidden">
            <div className="px-4 py-3 border-b border-[#2C364A] flex flex-wrap items-baseline justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[#EDF2F7]">
                  Sampled uncalibrated false negatives caught by MorphCheck
                </h2>
                <p className="text-xs text-[#8E9BAE] mt-0.5">
                  Select any missed OOD bracket below to inspect its 3D stress field and live FEA verification.
                </p>
              </div>
              <span className="text-xs font-mono-num text-[#FCA5A5]">
                Showing top {Math.min(5, missedPoints.length)} of {missedPoints.length} missed
              </span>
            </div>
            <table className="w-full text-left text-xs">
              <thead className="bg-[#141923] border-b border-[#2C364A] text-[#8E9BAE]">
                <tr>
                  <th className="py-2 px-4 font-medium">Geometry (t / r / L)</th>
                  <th className="py-2 px-4 font-medium">Tip load</th>
                  <th className="py-2 px-4 font-medium">Uncalibrated GNN</th>
                  <th className="py-2 px-4 font-medium">Conformal bound</th>
                  <th className="py-2 px-4 font-medium">Ground-truth FEA</th>
                  <th className="py-2 px-4 font-medium text-right">Inspect</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#2C364A] font-mono-num">
                {[...missedPoints]
                  .sort((a, b) => b.true_peak_mpa - a.true_peak_mpa)
                  .slice(0, 5)
                  .map((s) => (
                    <tr key={s.index} className="hover:bg-[#141923]/60">
                      <td className="py-2 px-4 text-[#CBD5E1]">
                        {s.wall_thickness.toFixed(1)} / {s.fillet_radius.toFixed(1)} /{" "}
                        {s.flange_length.toFixed(0)} mm
                      </td>
                      <td className="py-2 px-4 text-[#CBD5E1]">{s.tip_load.toFixed(0)} N</td>
                      <td className="py-2 px-4 text-[#86EFAC]">
                        {s.uncalibrated_pred_mpa.toFixed(1)} MPa
                      </td>
                      <td className="py-2 px-4 text-[#FCD34D]">
                        {s.conformal_upper_mpa.toFixed(1)} MPa
                      </td>
                      <td className="py-2 px-4 text-[#FCA5A5] font-semibold">
                        {s.true_peak_mpa.toFixed(1)} MPa
                      </td>
                      <td className="py-2 px-4 text-right font-sans">
                        {onInspectSample && (
                          <button
                            type="button"
                            onClick={() =>
                              onInspectSample({
                                wall_thickness: Number(s.wall_thickness.toFixed(1)),
                                fillet_radius: Number(s.fillet_radius.toFixed(1)),
                                flange_length: Number(s.flange_length.toFixed(1)),
                                hole_radius: Number(s.hole_radius.toFixed(1)),
                                tip_load: Math.round(s.tip_load / 10) * 10,
                              })
                            }
                            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-xs bg-[#141923] hover:bg-[#3B82F6] border border-[#2C364A] hover:border-[#3B82F6] text-[#EDF2F7] text-xs font-medium transition-colors cursor-pointer"
                          >
                            <Box className="w-3 h-3" />
                            Load in 3D workbench
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
