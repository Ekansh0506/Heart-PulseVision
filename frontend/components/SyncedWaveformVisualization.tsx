"use client";

import { useEffect, useRef, useState, useCallback } from "react";
import { motion } from "framer-motion";

export function SyncedWaveformVisualization() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [bpm] = useState(72);
  const [currentPhase, setCurrentPhase] = useState<"S1" | "systole" | "S2" | "diastole">("S1");
  const animationRef = useRef<number>();
  const dataRef = useRef<number[]>([]);
  const offsetRef = useRef(0);

  const beatDuration = (60000 / bpm) * 3;

  const generatePCGValue = useCallback((cyclePosition: number): number => {
    if (cyclePosition < 0.1) {
      const s1Phase = cyclePosition / 0.1;
      const envelope = Math.sin(s1Phase * Math.PI);
      return Math.sin(s1Phase * Math.PI * 12) * envelope * 0.85;
    } else if (cyclePosition < 0.4) {
      return 0;
    } else if (cyclePosition < 0.5) {
      const s2Phase = (cyclePosition - 0.4) / 0.1;
      const envelope = Math.sin(s2Phase * Math.PI);
      return Math.sin(s2Phase * Math.PI * 10) * envelope * 0.6;
    } else {
      return 0;
    }
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    const phases = [
      { name: "S1" as const, duration: 0.1 },
      { name: "systole" as const, duration: 0.3 },
      { name: "S2" as const, duration: 0.1 },
      { name: "diastole" as const, duration: 0.5 },
    ];

    let canvasWidth = 0;
    let canvasHeight = 0;
    let dpr = 1;

    const resizeCanvas = () => {
      const rect = canvas.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvasWidth = rect.width;
      canvasHeight = rect.height;
      canvas.width = canvasWidth * dpr;
      canvas.height = canvasHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      
      const dataLength = Math.ceil(canvasWidth) + 100;
      if (dataRef.current.length !== dataLength) {
        dataRef.current = new Array(dataLength).fill(0);
      }
    };

    resizeCanvas();
    window.addEventListener("resize", resizeCanvas);

    let lastTime = 0;
    const samplesPerSecond = 200;
    const msPerSample = 1000 / samplesPerSecond;
    let sampleAccumulator = 0;
    let totalElapsed = 0;

    const draw = (timestamp: number) => {
      if (!lastTime) lastTime = timestamp;
      const deltaTime = Math.min(timestamp - lastTime, 50);
      lastTime = timestamp;
      totalElapsed += deltaTime;
      sampleAccumulator += deltaTime;

      const cyclePosition = (totalElapsed % beatDuration) / beatDuration;
      let accumulatedDuration = 0;
      for (const phase of phases) {
        accumulatedDuration += phase.duration;
        if (cyclePosition < accumulatedDuration) {
          setCurrentPhase(phase.name);
          break;
        }
      }

      while (sampleAccumulator >= msPerSample) {
        sampleAccumulator -= msPerSample;
        const sampleCyclePos = ((totalElapsed - sampleAccumulator) % beatDuration) / beatDuration;
        const value = generatePCGValue(sampleCyclePos);
        dataRef.current.push(value);
        if (dataRef.current.length > canvasWidth + 100) {
          dataRef.current.shift();
        }
      }

      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, canvasWidth, canvasHeight);

      ctx.strokeStyle = "rgba(239, 68, 68, 0.15)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, canvasHeight / 2);
      ctx.lineTo(canvasWidth, canvasHeight / 2);
      ctx.stroke();

      for (let i = 0; i <= 4; i++) {
        const y = (canvasHeight / 4) * i;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.03)";
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(canvasWidth, y);
        ctx.stroke();
      }

      const data = dataRef.current;
      const startIdx = Math.max(0, data.length - Math.ceil(canvasWidth));
      
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 2;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();

      let firstPoint = true;
      for (let i = startIdx; i < data.length; i++) {
        const x = i - startIdx;
        const amplitude = data[i];
        const y = canvasHeight / 2 - amplitude * (canvasHeight / 2) * 0.8;

        if (firstPoint) {
          ctx.moveTo(x, y);
          firstPoint = false;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();

      // Removed thick blurred stroke that caused glitchy/blurred look
      
      animationRef.current = requestAnimationFrame(draw);
    };

    animationRef.current = requestAnimationFrame(draw);

    return () => {
      window.removeEventListener("resize", resizeCanvas);
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, [bpm, beatDuration, generatePCGValue]);

  const phaseColors = {
    S1: "bg-red-500",
    systole: "bg-orange-500",
    S2: "bg-pink-500",
    diastole: "bg-blue-500",
  };

  const phaseDescriptions = {
    S1: "First Heart Sound (Lub)",
    systole: "Ventricular Contraction",
    S2: "Second Heart Sound (Dub)",
    diastole: "Ventricular Relaxation",
  };

  return (
    <div className="bg-slate-900/50 backdrop-blur-sm rounded-2xl p-6 border border-slate-700/50">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-xl font-semibold text-white">Real-time PCG Waveform</h3>
        <div className="flex items-center gap-4">
          <motion.div
            animate={{
              scale: currentPhase === "S1" || currentPhase === "S2" ? [1, 1.3, 1] : 1,
            }}
            transition={{ duration: 0.2 }}
            className="flex items-center gap-2"
          >
            <div className="w-3 h-3 rounded-full bg-red-500 animate-pulse" />
            <span className="text-red-400 font-mono text-lg">{bpm} BPM</span>
          </motion.div>
        </div>
      </div>

      <div className="relative h-40 mb-4">
        <canvas
          ref={canvasRef}
          className="w-full h-full rounded-lg"
          style={{ imageRendering: "auto" }}
        />
        <div className="absolute top-2 left-2 flex gap-2">
          <span className="text-xs text-slate-400 bg-slate-800/80 px-2 py-1 rounded">
            S1
          </span>
          <span className="text-xs text-slate-400 bg-slate-800/80 px-2 py-1 rounded">
            S2
          </span>
        </div>
      </div>

      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <motion.div
            key={currentPhase}
            initial={{ scale: 0.8, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            className={`px-3 py-1 rounded-full text-white text-sm font-medium ${phaseColors[currentPhase]}`}
          >
            {currentPhase}
          </motion.div>
          <span className="text-slate-400 text-sm">{phaseDescriptions[currentPhase]}</span>
        </div>

        <div className="flex gap-2">
          {(["S1", "systole", "S2", "diastole"] as const).map((phase) => (
            <div
              key={phase}
              className={`w-2 h-2 rounded-full transition-all duration-200 ${
                currentPhase === phase ? phaseColors[phase] : "bg-slate-600"
              }`}
            />
          ))}
        </div>
      </div>

      <div className="mt-4 grid grid-cols-4 gap-2 text-center text-xs">
        <div className="bg-red-500/10 rounded p-2">
          <div className="text-red-400 font-semibold">S1 (Lub)</div>
          <div className="text-slate-500">AV Valves Close</div>
        </div>
        <div className="bg-orange-500/10 rounded p-2">
          <div className="text-orange-400 font-semibold">Systole</div>
          <div className="text-slate-500">Blood Ejection</div>
        </div>
        <div className="bg-pink-500/10 rounded p-2">
          <div className="text-pink-400 font-semibold">S2 (Dub)</div>
          <div className="text-slate-500">SL Valves Close</div>
        </div>
        <div className="bg-blue-500/10 rounded p-2">
          <div className="text-blue-400 font-semibold">Diastole</div>
          <div className="text-slate-500">Heart Filling</div>
        </div>
      </div>
    </div>
  );
}
