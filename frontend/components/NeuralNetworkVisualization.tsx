"use client";

import { useState, useEffect, useRef } from "react";
import { motion } from "framer-motion";

interface Particle {
  id: number;
  x: number;
  y: number;
  targetX: number;
  targetY: number;
  progress: number;
  layer: number;
  speed: number;
}

const layers = [
  { name: "Input", neurons: 20, color: "#3b82f6", description: "MFCC Features" },
  { name: "Dense 1", neurons: 64, color: "#8b5cf6", description: "256 units, ReLU" },
  { name: "Dense 2", neurons: 32, color: "#ec4899", description: "128 units, ReLU" },
  { name: "Dense 3", neurons: 16, color: "#f97316", description: "64 units, ReLU" },
  { name: "Output", neurons: 2, color: "#22c55e", description: "Softmax" },
];

export function NeuralNetworkVisualization() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [activeLayer, setActiveLayer] = useState(0);
  const [prediction, setPrediction] = useState({ normal: 0.87, abnormal: 0.13 });
  const [isProcessing, setIsProcessing] = useState(true);
  const particlesRef = useRef<Particle[]>([]);
  const animationRef = useRef<number>();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const resizeCanvas = () => {
      const rect = canvas.getBoundingClientRect();
      canvas.width = rect.width * window.devicePixelRatio;
      canvas.height = rect.height * window.devicePixelRatio;
      ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
    };

    resizeCanvas();
    window.addEventListener("resize", resizeCanvas);

    const width = canvas.getBoundingClientRect().width;
    const height = canvas.getBoundingClientRect().height;
    const layerSpacing = width / (layers.length + 1);

    const getNeuronPositions = (layerIndex: number) => {
      const layer = layers[layerIndex];
      const maxDisplay = Math.min(layer.neurons, 8);
      const spacing = height / (maxDisplay + 1);
      const x = layerSpacing * (layerIndex + 1);
      const positions: { x: number; y: number }[] = [];

      for (let i = 0; i < maxDisplay; i++) {
        positions.push({ x, y: spacing * (i + 1) });
      }
      return positions;
    };

    const createParticle = (): Particle => {
      const startLayer = Math.floor(Math.random() * (layers.length - 1));
      const startPositions = getNeuronPositions(startLayer);
      const endPositions = getNeuronPositions(startLayer + 1);
      const startNeuron = startPositions[Math.floor(Math.random() * startPositions.length)];
      const endNeuron = endPositions[Math.floor(Math.random() * endPositions.length)];

      return {
        id: Math.random(),
        x: startNeuron.x,
        y: startNeuron.y,
        targetX: endNeuron.x,
        targetY: endNeuron.y,
        progress: 0,
        layer: startLayer,
        speed: 0.01 + Math.random() * 0.02,
      };
    };

    for (let i = 0; i < 15; i++) {
      particlesRef.current.push(createParticle());
    }

    const draw = () => {
      ctx.fillStyle = "rgba(15, 23, 42, 0.2)";
      ctx.fillRect(0, 0, width, height);

      for (let i = 0; i < layers.length - 1; i++) {
        const startPositions = getNeuronPositions(i);
        const endPositions = getNeuronPositions(i + 1);

        ctx.strokeStyle = "rgba(100, 116, 139, 0.1)";
        ctx.lineWidth = 0.5;

        for (const start of startPositions) {
          for (const end of endPositions) {
            ctx.beginPath();
            ctx.moveTo(start.x, start.y);
            ctx.lineTo(end.x, end.y);
            ctx.stroke();
          }
        }
      }

      layers.forEach((layer, layerIndex) => {
        const positions = getNeuronPositions(layerIndex);
        const isActive = layerIndex <= activeLayer;

        positions.forEach((pos, neuronIndex) => {
          const gradient = ctx.createRadialGradient(pos.x, pos.y, 0, pos.x, pos.y, 12);
          gradient.addColorStop(0, isActive ? layer.color : "rgba(100, 116, 139, 0.5)");
          gradient.addColorStop(1, "transparent");

          if (isActive) {
            ctx.shadowBlur = 15;
            ctx.shadowColor = layer.color;
          }

          ctx.fillStyle = gradient;
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, 8, 0, Math.PI * 2);
          ctx.fill();

          ctx.shadowBlur = 0;

          ctx.fillStyle = isActive ? layer.color : "rgba(100, 116, 139, 0.8)";
          ctx.beginPath();
          ctx.arc(pos.x, pos.y, 4, 0, Math.PI * 2);
          ctx.fill();

          if (isActive && neuronIndex === 0) {
            const pulseSize = 4 + Math.sin(Date.now() * 0.005) * 2;
            ctx.strokeStyle = layer.color;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.arc(pos.x, pos.y, pulseSize + 6, 0, Math.PI * 2);
            ctx.stroke();
          }
        });

        if (layers[layerIndex].neurons > 8) {
          ctx.fillStyle = "rgba(148, 163, 184, 0.6)";
          ctx.font = "10px sans-serif";
          ctx.textAlign = "center";
          const x = layerSpacing * (layerIndex + 1);
          ctx.fillText("...", x, height / 2 + 20);
        }
      });

      particlesRef.current = particlesRef.current.map((particle) => {
        particle.progress += particle.speed;

        if (particle.progress >= 1) {
          return createParticle();
        }

        const currentX = particle.x + (particle.targetX - particle.x) * particle.progress;
        const currentY = particle.y + (particle.targetY - particle.y) * particle.progress;

        const gradient = ctx.createRadialGradient(currentX, currentY, 0, currentX, currentY, 6);
        gradient.addColorStop(0, layers[particle.layer].color);
        gradient.addColorStop(1, "transparent");

        ctx.fillStyle = gradient;
        ctx.beginPath();
        ctx.arc(currentX, currentY, 4, 0, Math.PI * 2);
        ctx.fill();

        return particle;
      });

      animationRef.current = requestAnimationFrame(draw);
    };

    draw();

    return () => {
      window.removeEventListener("resize", resizeCanvas);
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, [activeLayer]);

  useEffect(() => {
    if (!isProcessing) return;

    const interval = setInterval(() => {
      setActiveLayer((prev) => {
        const next = (prev + 1) % layers.length;
        if (next === layers.length - 1) {
          setPrediction({
            normal: 0.8 + Math.random() * 0.15,
            abnormal: 0.05 + Math.random() * 0.1,
          });
        }
        return next;
      });
    }, 800);

    return () => clearInterval(interval);
  }, [isProcessing]);

  return (
    <div className="bg-slate-900/50 backdrop-blur-sm rounded-2xl p-6 border border-slate-700/50">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-xl font-semibold text-white">Neural Network Classification</h3>
        <button
          onClick={() => setIsProcessing(!isProcessing)}
          className="px-3 py-1 rounded-lg bg-slate-700 hover:bg-slate-600 text-sm text-white transition-colors"
        >
          {isProcessing ? "Pause" : "Play"}
        </button>
      </div>

      <div className="relative h-64 mb-4">
        <canvas
          ref={canvasRef}
          className="w-full h-full rounded-lg bg-slate-950"
          style={{ width: "100%", height: "100%" }}
        />
      </div>

      <div className="flex justify-between mb-4">
        {layers.map((layer, index) => (
          <motion.div
            key={layer.name}
            className={`text-center px-2 py-1 rounded-lg transition-all ${
              index <= activeLayer ? "bg-slate-800" : "bg-transparent"
            }`}
            animate={{
              scale: index === activeLayer ? 1.05 : 1,
            }}
          >
            <div
              className="w-3 h-3 rounded-full mx-auto mb-1"
              style={{ backgroundColor: index <= activeLayer ? layer.color : "#475569" }}
            />
            <div className={`text-xs font-medium ${index <= activeLayer ? "text-white" : "text-slate-500"}`}>
              {layer.name}
            </div>
            <div className="text-[10px] text-slate-500">{layer.neurons} units</div>
          </motion.div>
        ))}
      </div>

      <div className="grid grid-cols-2 gap-4">
        <div className="bg-green-500/10 rounded-xl p-4 border border-green-500/20">
          <div className="flex items-center justify-between mb-2">
            <span className="text-green-400 font-semibold">Normal</span>
            <span className="text-green-300 font-mono text-lg">
              {(prediction.normal * 100).toFixed(1)}%
            </span>
          </div>
          <div className="h-2 bg-slate-700 rounded-full overflow-hidden">
            <motion.div
              className="h-full bg-gradient-to-r from-green-500 to-emerald-400"
              initial={{ width: 0 }}
              animate={{ width: `${prediction.normal * 100}%` }}
              transition={{ duration: 0.5 }}
            />
          </div>
        </div>

        <div className="bg-red-500/10 rounded-xl p-4 border border-red-500/20">
          <div className="flex items-center justify-between mb-2">
            <span className="text-red-400 font-semibold">Abnormal</span>
            <span className="text-red-300 font-mono text-lg">
              {(prediction.abnormal * 100).toFixed(1)}%
            </span>
          </div>
          <div className="h-2 bg-slate-700 rounded-full overflow-hidden">
            <motion.div
              className="h-full bg-gradient-to-r from-red-500 to-rose-400"
              initial={{ width: 0 }}
              animate={{ width: `${prediction.abnormal * 100}%` }}
              transition={{ duration: 0.5 }}
            />
          </div>
        </div>
      </div>

      <div className="mt-4 flex items-center justify-center gap-2 text-sm">
        <div className="flex items-center gap-1">
          <div className="w-2 h-2 rounded-full bg-blue-500" />
          <span className="text-slate-400">Input</span>
        </div>
        <span className="text-slate-600">→</span>
        <div className="flex items-center gap-1">
          <div className="w-2 h-2 rounded-full bg-purple-500" />
          <span className="text-slate-400">Hidden</span>
        </div>
        <span className="text-slate-600">→</span>
        <div className="flex items-center gap-1">
          <div className="w-2 h-2 rounded-full bg-green-500" />
          <span className="text-slate-400">Output</span>
        </div>
      </div>
    </div>
  );
}
