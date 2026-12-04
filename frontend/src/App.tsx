import { useCallback, useEffect, useRef, useState } from "react";
import { Activity, BarChart3, Box } from "lucide-react";
import {
  BenchmarkReport,
  BracketParams,
  ConfigResponse,
  FieldDisplayMode,
  PredictResponse,
  PresetItem,
  VerifyResponse,
} from "./types";
import { BracketViewport } from "./components/BracketViewport";
import { ParamSliders } from "./components/ParamSliders";
import { SafetyHud } from "./components/SafetyHud";
import { BenchmarkView } from "./components/BenchmarkView";

const DEFAULT_PARAMS: BracketParams = {
  wall_thickness: 12.5,
  fillet_radius: 7.5,
  flange_length: 80.0,
  hole_radius: 5.5,
  tip_load: 1350.0,
};

export function App() {
  const [view, setView] = useState<"workbench" | "benchmark">("workbench");
  const [config, setConfig] = useState<ConfigResponse | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkReport | null>(null);
  const [params, setParams] = useState<BracketParams>(DEFAULT_PARAMS);
  const [activePresetId, setActivePresetId] = useState<string | null>("nominal_safe");

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [verification, setVerification] = useState<VerifyResponse | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [autoVerify, setAutoVerify] = useState(true);

  const [displayMode, setDisplayMode] = useState<FieldDisplayMode>("stress");
  const [showWireframe, setShowWireframe] = useState(false);
  const [exaggerateDeformation, setExaggerateDeformation] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const predictAbortRef = useRef<AbortController | null>(null);
  const verifyAbortRef = useRef<AbortController | null>(null);
  const verifyTimerRef = useRef<number | null>(null);

  // Initial config + benchmark load
  useEffect(() => {
    let active = true;
    async function boot() {
      try {
        const [cfgRes, benchRes] = await Promise.all([
          fetch("/api/config"),
          fetch("/api/benchmark"),
        ]);
        if (!cfgRes.ok) {
          throw new Error(`API config failed (${cfgRes.status})`);
        }
        const cfg: ConfigResponse = await cfgRes.json();
        if (!active) return;
        setConfig(cfg);
        if (benchRes.ok) {
          setBenchmark(await benchRes.json());
        }
      } catch (e) {
        if (active) {
          setError(e instanceof Error ? e.message : "Failed to connect to MorphCheck backend.");
        }
      }
    }
    boot();
    return () => {
      active = false;
    };
  }, []);

  const runVerify = useCallback(
    async (targetParams: BracketParams, uncalPeak?: number) => {
      verifyAbortRef.current?.abort();
      const ctrl = new AbortController();
      verifyAbortRef.current = ctrl;
      setVerifying(true);
      try {
        const res = await fetch("/api/verify", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            ...targetParams,
            uncalibrated_peak_mpa: uncalPeak,
          }),
          signal: ctrl.signal,
        });
        if (!res.ok) throw new Error(`FEA verification failed (${res.status})`);
        const data: VerifyResponse = await res.json();
        setVerification(data);
        setDisplayMode("fea");
      } catch (e) {
        if ((e as Error).name !== "AbortError") {
          setError(e instanceof Error ? e.message : "FEA verification failed.");
        }
      } finally {
        if (!ctrl.signal.aborted) {
          setVerifying(false);
        }
      }
    },
    []
  );

  // Real-time surrogate prediction on every parameter change
  useEffect(() => {
    if (!config) return;

    predictAbortRef.current?.abort();
    const ctrl = new AbortController();
    predictAbortRef.current = ctrl;

    if (verifyTimerRef.current !== null) {
      window.clearTimeout(verifyTimerRef.current);
      verifyTimerRef.current = null;
    }

    // Clear stale FEA overlay while user edits geometry
    setVerification(null);
    setDisplayMode((prev) => (prev === "fea" ? "stress" : prev));

    async function runPredict() {
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(params),
          signal: ctrl.signal,
        });
        if (!res.ok) throw new Error(`Predict failed (${res.status})`);
        const data: PredictResponse = await res.json();
        setPrediction(data);
        setError(null);

        // Automatic Solver Escalation when conformal gate triggers
        if (data.should_escalate && autoVerify) {
          verifyTimerRef.current = window.setTimeout(() => {
            runVerify(params, data.uncalibrated_peak_mpa);
          }, 220);
        }
      } catch (e) {
        if ((e as Error).name !== "AbortError") {
          setError(e instanceof Error ? e.message : "Prediction request failed.");
        }
      }
    }

    runPredict();
    return () => {
      ctrl.abort();
      if (verifyTimerRef.current !== null) {
        window.clearTimeout(verifyTimerRef.current);
      }
    };
  }, [params, config, autoVerify, runVerify]);

  const handleChangeParam = (key: keyof BracketParams, value: number) => {
    setActivePresetId(null);
    setParams((prev) => ({ ...prev, [key]: value }));
  };

  const handleSelectPreset = (preset: PresetItem) => {
    setActivePresetId(preset.id);
    setParams({ ...preset.params });
  };

  const handleReset = () => {
    setActivePresetId("nominal_safe");
    setParams(DEFAULT_PARAMS);
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-[#141923] text-[#EDF2F7] overflow-hidden">
      {/* Top Instrument Bar (48px) */}
      <header className="h-12 shrink-0 bg-[#1D2432] border-b border-[#2C364A] px-4 flex items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2">
            <div className="w-2.5 h-2.5 rounded-xs bg-[#3B82F6]" />
            <span className="text-sm font-semibold tracking-tight text-[#EDF2F7]">
              MorphCheck
            </span>
          </div>
          <span className="h-4 w-px bg-[#2C364A]" />
          <span className="text-xs text-[#8E9BAE] hidden sm:inline">
            {config
              ? `${config.material_name} (Yield ${config.yield_strength_mpa} MPa)`
              : "Loading material specification..."}
          </span>
          {config && (
            <span className="hidden md:inline-flex items-center px-2 py-0.5 rounded-xs text-[11px] font-mono-num bg-[#141923] border border-[#2C364A] text-[#93C5FD]">
              {config.mode === "full"
                ? `${Math.round(config.mesh.num_tets / 1000)}k-tet ensemble`
                : "Demo mesh"}
            </span>
          )}
        </div>

        {/* View Switcher */}
        <nav className="flex items-center bg-[#141923] border border-[#2C364A] rounded p-0.5">
          <button
            type="button"
            onClick={() => setView("workbench")}
            className={`px-3 py-1 rounded-xs text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
              view === "workbench"
                ? "bg-[#3B82F6] text-white"
                : "text-[#8E9BAE] hover:text-[#EDF2F7]"
            }`}
          >
            <Box className="w-3.5 h-3.5" />
            Workbench
          </button>
          <button
            type="button"
            onClick={() => setView("benchmark")}
            className={`px-3 py-1 rounded-xs text-xs font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
              view === "benchmark"
                ? "bg-[#3B82F6] text-white"
                : "text-[#8E9BAE] hover:text-[#EDF2F7]"
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            Benchmark
          </button>
        </nav>

        {/* Live Latency & Speedup Readout */}
        <div className="flex items-center gap-2 text-xs">
          {prediction ? (
            <div className="flex items-center gap-2 bg-[#141923] border border-[#2C364A] rounded px-2.5 py-1 font-mono-num">
              <Activity className="w-3.5 h-3.5 text-[#3B82F6]" />
              <span className="text-[#EDF2F7]">{prediction.inference_ms.toFixed(1)} ms</span>
              <span className="text-[#8E9BAE]">vs {prediction.baseline_fea_ms.toFixed(0)} ms FEA</span>
              <span className="text-[#22C55E] font-semibold">
                {prediction.speedup_x.toFixed(0)}x faster
              </span>
            </div>
          ) : (
            <span className="text-xs text-[#8E9BAE]">Connecting to backend...</span>
          )}
        </div>
      </header>

      {error && (
        <div className="bg-[#EF4444]/15 border-b border-[#EF4444]/60 text-[#FCA5A5] text-xs px-4 py-2">
          {error}
        </div>
      )}

      {/* Main Content Area */}
      {view === "workbench" ? (
        <main className="flex-1 flex min-h-0">
          {config && (
            <ParamSliders
              sliders={config.sliders}
              presets={config.presets}
              params={params}
              activePresetId={activePresetId}
              displayMode={displayMode}
              hasVerification={verification !== null}
              showWireframe={showWireframe}
              exaggerateDeformation={exaggerateDeformation}
              onChangeParam={handleChangeParam}
              onSelectPreset={handleSelectPreset}
              onDisplayModeChange={setDisplayMode}
              onToggleWireframe={() => setShowWireframe((v) => !v)}
              onToggleDeformation={() => setExaggerateDeformation((v) => !v)}
              onReset={handleReset}
            />
          )}

          <BracketViewport
            surfaceTris={config?.mesh.surface_tris ?? []}
            params={params}
            prediction={prediction}
            verification={verification}
            verifying={verifying}
            displayMode={displayMode}
            showWireframe={showWireframe}
            exaggerateDeformation={exaggerateDeformation}
            yieldStrengthMpa={config?.yield_strength_mpa ?? 276}
          />

          <SafetyHud
            prediction={prediction}
            verification={verification}
            verifying={verifying}
            autoVerify={autoVerify}
            yieldStrengthMpa={config?.yield_strength_mpa ?? 276}
            onToggleAutoVerify={() => setAutoVerify((v) => !v)}
            onManualVerify={() => runVerify(params, prediction?.uncalibrated_peak_mpa)}
          />
        </main>
      ) : (
        <BenchmarkView
          report={benchmark}
          onInspectSample={(sampleParams) => {
            setActivePresetId(null);
            setParams(sampleParams);
            setView("workbench");
          }}
        />
      )}
    </div>
  );
}

export default App;
