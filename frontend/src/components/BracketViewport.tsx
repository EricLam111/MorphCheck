import { useEffect, useMemo, useRef } from "react";
import { Canvas } from "@react-three/fiber";
import { Grid, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Loader2, ShieldAlert, CheckCircle2 } from "lucide-react";
import {
  BracketParams,
  FieldDisplayMode,
  PredictResponse,
  VerifyResponse,
} from "../types";
import { stressToRGB, uncertaintyToRGB } from "../utils/colormap";

interface BracketMeshProps {
  surfaceTris: number[];
  coords: number[];
  fieldValues: number[];
  displacement: number[];
  displayMode: FieldDisplayMode;
  showWireframe: boolean;
  exaggerateDeformation: boolean;
  params: BracketParams;
}

function BracketMesh({
  surfaceTris,
  coords,
  fieldValues,
  displacement,
  displayMode,
  showWireframe,
  exaggerateDeformation,
  params,
}: BracketMeshProps) {
  const geomRef = useRef<THREE.BufferGeometry>(null);

  const numNodes = coords.length / 3;
  const { positionBuf, colorBuf, indexArr } = useMemo(() => {
    return {
      positionBuf: new Float32Array(numNodes * 3),
      colorBuf: new Float32Array(numNodes * 3),
      indexArr: new Uint32Array(surfaceTris),
    };
  }, [numNodes, surfaceTris]);

  useEffect(() => {
    const geom = geomRef.current;
    if (!geom || coords.length === 0) return;

    const scaleDisp = exaggerateDeformation ? 18.0 : 0.0;
    const centerX = (params.wall_thickness + params.flange_length) * 0.45;
    const centerY = 38.0;

    for (let i = 0; i < numNodes; i++) {
      const ix = i * 3;
      const dx = scaleDisp > 0 && displacement.length > ix + 2 ? displacement[ix] * scaleDisp : 0;
      const dy = scaleDisp > 0 && displacement.length > ix + 2 ? displacement[ix + 1] * scaleDisp : 0;
      const dz = scaleDisp > 0 && displacement.length > ix + 2 ? displacement[ix + 2] * scaleDisp : 0;

      // Scale mm -> scene units (1 unit = 20 mm) centered nicely in viewport
      positionBuf[ix] = (coords[ix] + dx - centerX) / 20.0;
      positionBuf[ix + 1] = (coords[ix + 1] + dy - centerY) / 20.0;
      positionBuf[ix + 2] = (coords[ix + 2] + dz) / 20.0;

      const val = fieldValues[i] ?? 0;
      const [r, g, b] =
        displayMode === "uncertainty"
          ? uncertaintyToRGB(val, 45)
          : stressToRGB(val, 320);
      colorBuf[ix] = r;
      colorBuf[ix + 1] = g;
      colorBuf[ix + 2] = b;
    }

    const posAttr = geom.getAttribute("position") as THREE.BufferAttribute | undefined;
    const colAttr = geom.getAttribute("color") as THREE.BufferAttribute | undefined;

    if (!posAttr) {
      geom.setAttribute("position", new THREE.BufferAttribute(positionBuf, 3));
    } else {
      posAttr.needsUpdate = true;
    }

    if (!colAttr) {
      geom.setAttribute("color", new THREE.BufferAttribute(colorBuf, 3));
    } else {
      colAttr.needsUpdate = true;
    }

    if (!geom.getIndex()) {
      geom.setIndex(new THREE.BufferAttribute(indexArr, 1));
    }

    geom.computeVertexNormals();
    geom.computeBoundingSphere();
  }, [
    coords,
    fieldValues,
    displacement,
    displayMode,
    exaggerateDeformation,
    numNodes,
    positionBuf,
    colorBuf,
    indexArr,
    params.wall_thickness,
    params.flange_length,
  ]);

  // Dynamic tip load arrow position & scale
  const centerX = (params.wall_thickness + params.flange_length) * 0.45;
  const tipX = (params.wall_thickness + params.flange_length - centerX) / 20.0;
  const tipY = (params.wall_thickness - 38.0) / 20.0;
  const arrowLen = 0.55 + (params.tip_load / 4200.0) * 0.9;

  // Fixed mounting plate visual cue behind x = 0
  const backX = -centerX / 20.0 - 0.08;
  const mountY = (61.0 - 38.0) / 20.0;

  return (
    <group>
      <mesh>
        <bufferGeometry ref={geomRef} />
        <meshStandardMaterial
          vertexColors
          roughness={0.38}
          metalness={0.18}
          side={THREE.DoubleSide}
        />
      </mesh>

      {showWireframe && (
        <mesh>
          <bufferGeometry
            attach="geometry"
            onUpdate={(g) => {
              if (geomRef.current) {
                g.setAttribute("position", geomRef.current.getAttribute("position"));
                g.setIndex(geomRef.current.getIndex());
              }
            }}
          />
          <meshBasicMaterial color="#0f141c" wireframe transparent opacity={0.28} />
        </mesh>
      )}

      {/* Fixed mounting datum backing plate */}
      <mesh position={[backX, mountY, 0]}>
        <boxGeometry args={[0.1, 2.0, 2.25]} />
        <meshStandardMaterial color="#2c364a" roughness={0.7} metalness={0.4} transparent opacity={0.45} />
      </mesh>

      {/* Downward tip load force vector */}
      <group position={[tipX - 0.12, tipY + arrowLen + 0.18, 0]}>
        <mesh position={[0, -arrowLen * 0.45, 0]}>
          <cylinderGeometry args={[0.045, 0.045, arrowLen * 0.8, 12]} />
          <meshStandardMaterial color="#f59e0b" emissive="#f59e0b" emissiveIntensity={0.25} />
        </mesh>
        <mesh position={[0, -arrowLen * 0.95, 0]} rotation={[Math.PI, 0, 0]}>
          <coneGeometry args={[0.13, 0.28, 16]} />
          <meshStandardMaterial color="#f59e0b" emissive="#f59e0b" emissiveIntensity={0.3} />
        </mesh>
      </group>
    </group>
  );
}

interface BracketViewportProps {
  surfaceTris: number[];
  params: BracketParams;
  prediction: PredictResponse | null;
  verification: VerifyResponse | null;
  verifying: boolean;
  displayMode: FieldDisplayMode;
  showWireframe: boolean;
  exaggerateDeformation: boolean;
  yieldStrengthMpa: number;
}

export function BracketViewport({
  surfaceTris,
  params,
  prediction,
  verification,
  verifying,
  displayMode,
  showWireframe,
  exaggerateDeformation,
  yieldStrengthMpa,
}: BracketViewportProps) {
  const activeMode: FieldDisplayMode =
    displayMode === "fea" && !verification ? "stress" : displayMode;

  const coords =
    activeMode === "fea" && verification
      ? verification.coords
      : prediction?.coords ?? [];

  const fieldValues =
    activeMode === "fea" && verification
      ? verification.nodal_von_mises
      : activeMode === "uncertainty"
        ? prediction?.nodal_uncertainty ?? []
        : prediction?.nodal_von_mises ?? [];

  const displacement =
    activeMode === "fea" && verification
      ? verification.nodal_displacement
      : prediction?.nodal_displacement ?? [];

  const yieldTickPct = Math.min(100, (yieldStrengthMpa / 320) * 100);

  return (
    <div className="relative flex-1 bg-[#0F141C] overflow-hidden select-none">
      <Canvas
        camera={{ position: [4.8, 3.2, 6.2], fov: 38 }}
        gl={{ antialias: true, powerPreference: "high-performance" }}
      >
        <color attach="background" args={["#0F141C"]} />
        <ambientLight intensity={0.65} />
        <directionalLight position={[8, 12, 8]} intensity={1.1} />
        <directionalLight position={[-6, -4, -8]} intensity={0.4} />

        {coords.length > 0 && surfaceTris.length > 0 && (
          <BracketMesh
            surfaceTris={surfaceTris}
            coords={coords}
            fieldValues={fieldValues}
            displacement={displacement}
            displayMode={activeMode}
            showWireframe={showWireframe}
            exaggerateDeformation={exaggerateDeformation}
            params={params}
          />
        )}

        <Grid
          position={[0, -2.35, 0]}
          args={[18, 18]}
          cellSize={0.5}
          cellThickness={0.5}
          cellColor="#1E293B"
          sectionSize={2.5}
          sectionThickness={1}
          sectionColor="#2C364A"
          fadeDistance={16}
          infiniteGrid
        />
        <OrbitControls makeDefault enableDamping dampingFactor={0.08} minDistance={2.5} maxDistance={14} />
      </Canvas>

      {/* Top-left active field & solver state pill */}
      <div className="absolute top-3 left-3 flex items-center gap-2 pointer-events-none">
        <div className="bg-[#1D2432]/92 border border-[#2C364A] rounded px-3 py-1.5 text-xs flex items-center gap-2">
          <span className="text-[#8E9BAE]">Active field:</span>
          <span className="font-medium text-[#EDF2F7]">
            {activeMode === "fea"
              ? "Ground-truth FEA stress"
              : activeMode === "uncertainty"
                ? "Ensemble raw uncertainty"
                : "Surrogate von Mises stress"}
          </span>
        </div>

        {verifying && (
          <div className="bg-[#F59E0B]/15 border border-[#F59E0B]/60 text-[#F59E0B] rounded px-3 py-1.5 text-xs flex items-center gap-2">
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
            <span>Running scikit-fem solver escalation</span>
          </div>
        )}

        {!verifying && verification && (
          <div
            className={`rounded px-3 py-1.5 text-xs flex items-center gap-1.5 border ${
              verification.is_unsafe
                ? "bg-[#EF4444]/15 border-[#EF4444]/60 text-[#FCA5A5]"
                : "bg-[#22C55E]/15 border-[#22C55E]/50 text-[#86EFAC]"
            }`}
          >
            {verification.is_unsafe ? (
              <ShieldAlert className="w-3.5 h-3.5 text-[#EF4444]" />
            ) : (
              <CheckCircle2 className="w-3.5 h-3.5 text-[#22C55E]" />
            )}
            <span>
              FEA verified:{" "}
              <strong className="font-mono-num text-[#EDF2F7]">
                {verification.true_peak_mpa.toFixed(1)} MPa
              </strong>{" "}
              ({verification.solve_time_ms.toFixed(0)} ms)
            </span>
          </div>
        )}
      </div>

      {/* Bottom-left calibrated engineering colorbar */}
      <div className="absolute bottom-4 left-4 bg-[#1D2432]/92 border border-[#2C364A] rounded p-3 w-64 pointer-events-none">
        <div className="flex items-center justify-between text-xs mb-1.5">
          <span className="text-[#EDF2F7] font-medium">
            {activeMode === "uncertainty" ? "Raw uncertainty (MPa)" : "von Mises stress (MPa)"}
          </span>
          <span className="font-mono-num text-[#8E9BAE]">
            {activeMode === "uncertainty" ? "0–45+" : "0–320+"}
          </span>
        </div>

        <div className="relative h-3 rounded-xs overflow-visible">
          <div
            className="w-full h-full rounded-xs"
            style={{
              background:
                activeMode === "uncertainty"
                  ? "linear-gradient(90deg, #1D283A 0%, #3B82F6 35%, #F59E0B 70%, #EF4444 100%)"
                  : "linear-gradient(90deg, #1E3A8A 0%, #06B6D4 25%, #22C55E 52%, #F59E0B 78%, #DC2626 100%)",
            }}
          />
          {activeMode !== "uncertainty" && (
            <div
              className="absolute -top-1 -bottom-1 w-0.5 bg-[#EDF2F7]"
              style={{ left: `${yieldTickPct}%` }}
            />
          )}
        </div>

        <div className="flex items-center justify-between text-[11px] font-mono-num text-[#8E9BAE] mt-1.5">
          <span>0</span>
          {activeMode !== "uncertainty" ? (
            <>
              <span>160</span>
              <span className="text-[#EDF2F7]">Yield {yieldStrengthMpa}</span>
            </>
          ) : (
            <>
              <span>22</span>
              <span>45+</span>
            </>
          )}
        </div>
      </div>

      {/* Bottom-right viewport hint */}
      <div className="absolute bottom-4 right-4 text-[11px] text-[#8E9BAE] bg-[#1D2432]/80 border border-[#2C364A] rounded px-2.5 py-1 pointer-events-none">
        Drag to orbit, scroll to zoom
      </div>
    </div>
  );
}
