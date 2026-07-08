"use client";

import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";

const steps = [
  {
    id: "raw",
    title: "Raw Audio Signal",
    description: "Original PCG recording from digital stethoscope",
    color: "from-blue-500 to-cyan-500",
    icon: "M9 19V6l12-3v13M9 19c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2zm12-3c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2zM9 10l12-3",
  },
  {
    id: "preprocess",
    title: "Pre-processing",
    description: "Noise reduction, normalization & segmentation",
    color: "from-purple-500 to-pink-500",
    icon: "M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z M15 12a3 3 0 11-6 0 3 3 0 016 0z",
  },
  {
    id: "spectrogram",
    title: "Spectrogram",
    description: "Time-frequency representation using STFT",
    color: "from-orange-500 to-red-500",
    icon: "M9 17V7m0 10a2 2 0 01-2 2H5a2 2 0 01-2-2V7a2 2 0 012-2h2a2 2 0 012 2m0 10a2 2 0 002 2h2a2 2 0 002-2M9 7a2 2 0 012-2h2a2 2 0 012 2m0 10V7m0 10a2 2 0 002 2h2a2 2 0 002-2V7a2 2 0 00-2-2h-2a2 2 0 00-2 2",
  },
  {
    id: "mfcc",
    title: "MFCC Extraction",
    description: "20 Mel-frequency cepstral coefficients",
    color: "from-green-500 to-emerald-500",
    icon: "M4 5a1 1 0 011-1h14a1 1 0 011 1v2a1 1 0 01-1 1H5a1 1 0 01-1-1V5zM4 13a1 1 0 011-1h6a1 1 0 011 1v6a1 1 0 01-1 1H5a1 1 0 01-1-1v-6zM16 13a1 1 0 011-1h2a1 1 0 011 1v6a1 1 0 01-1 1h-2a1 1 0 01-1-1v-6z",
  },
  {
    id: "features",
    title: "Feature Vector",
    description: "Statistical aggregation: mean, std, delta",
    color: "from-yellow-500 to-amber-500",
    icon: "M7 12l3-3 3 3 4-4M8 21l4-4 4 4M3 4h18M4 4h16v12a1 1 0 01-1 1H5a1 1 0 01-1-1V4z",
  },
];

function WaveformVisualization({ step }: { step: number }) {
  const [points, setPoints] = useState<number[]>([]);

  useEffect(() => {
    const generatePoints = () => {
      const newPoints: number[] = [];
      for (let i = 0; i < 50; i++) {
        if (step === 0) {
          const t = i / 50;
          if (t < 0.15 || (t > 0.4 && t < 0.55)) {
            newPoints.push(Math.sin(t * 30) * Math.exp(-((t % 0.4) * 10)) * 40 + (Math.random() - 0.5) * 10);
          } else {
            newPoints.push((Math.random() - 0.5) * 8);
          }
        } else if (step === 1) {
          const t = i / 50;
          if (t < 0.15 || (t > 0.4 && t < 0.55)) {
            newPoints.push(Math.sin(t * 30) * Math.exp(-((t % 0.4) * 10)) * 40);
          } else {
            newPoints.push(0);
          }
        } else {
          newPoints.push(Math.random() * 40 - 20);
        }
      }
      setPoints(newPoints);
    };

    generatePoints();
    const interval = setInterval(generatePoints, 100);
    return () => clearInterval(interval);
  }, [step]);

  return (
    <svg className="w-full h-16" viewBox="0 0 200 60">
      <path
        d={`M 0 30 ${points.map((p, i) => `L ${i * 4} ${30 - p}`).join(" ")}`}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        className="text-red-400"
      />
    </svg>
  );
}

function SpectrogramVisualization() {
  const [grid, setGrid] = useState<number[][]>([]);

  useEffect(() => {
    const generateGrid = () => {
      const newGrid: number[][] = [];
      for (let y = 0; y < 12; y++) {
        const row: number[] = [];
        for (let x = 0; x < 20; x++) {
          const isS1 = x < 4 || (x > 9 && x < 14);
          const freqFalloff = Math.exp(-y * 0.3);
          row.push(isS1 ? Math.random() * freqFalloff : Math.random() * 0.1);
        }
        newGrid.push(row);
      }
      setGrid(newGrid);
    };

    generateGrid();
    const interval = setInterval(generateGrid, 200);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="grid gap-0.5" style={{ gridTemplateColumns: `repeat(20, 1fr)` }}>
      {grid.map((row, y) =>
        row.map((value, x) => (
          <motion.div
            key={`${x}-${y}`}
            className="w-2 h-2 rounded-sm"
            style={{
              backgroundColor: `rgba(239, 68, 68, ${value})`,
            }}
            animate={{ opacity: [0.5, 1, 0.5] }}
            transition={{ duration: 0.5, delay: x * 0.02 }}
          />
        ))
      )}
    </div>
  );
}

function MFCCVisualization() {
  const [coefficients, setCoefficients] = useState<number[]>([]);

  useEffect(() => {
    const generateCoefficients = () => {
      const newCoeffs: number[] = [];
      for (let i = 0; i < 20; i++) {
        newCoeffs.push(Math.random() * 100 - 50);
      }
      setCoefficients(newCoeffs);
    };

    generateCoefficients();
    const interval = setInterval(generateCoefficients, 300);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="flex items-end gap-1 h-16 justify-center">
      {coefficients.map((coeff, i) => (
        <motion.div
          key={i}
          className="w-2 rounded-t bg-gradient-to-t from-green-500 to-emerald-400"
          initial={{ height: 0 }}
          animate={{ height: Math.abs(coeff) * 0.6 }}
          transition={{ duration: 0.2 }}
        />
      ))}
    </div>
  );
}

function FeatureVectorVisualization() {
  const features = ["Mean", "Std", "Max", "Min", "Delta", "Delta2"];
  const [values, setValues] = useState<number[]>([]);

  useEffect(() => {
    const generateValues = () => {
      setValues(features.map(() => Math.random()));
    };
    generateValues();
    const interval = setInterval(generateValues, 500);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="grid grid-cols-3 gap-2">
      {features.map((feature, i) => (
        <div key={feature} className="text-center">
          <div className="text-xs text-slate-400 mb-1">{feature}</div>
          <motion.div
            className="h-1.5 bg-gradient-to-r from-yellow-500 to-amber-400 rounded-full"
            initial={{ width: 0 }}
            animate={{ width: `${(values[i] || 0) * 100}%` }}
            transition={{ duration: 0.3 }}
          />
        </div>
      ))}
    </div>
  );
}

export function FeatureExtractionVisualization() {
  const [currentStep, setCurrentStep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);

  useEffect(() => {
    if (!isPlaying) return;

    const interval = setInterval(() => {
      setCurrentStep((prev) => (prev + 1) % steps.length);
    }, 3000);

    return () => clearInterval(interval);
  }, [isPlaying]);

  const renderVisualization = () => {
    switch (currentStep) {
      case 0:
      case 1:
        return <WaveformVisualization step={currentStep} />;
      case 2:
        return <SpectrogramVisualization />;
      case 3:
        return <MFCCVisualization />;
      case 4:
        return <FeatureVectorVisualization />;
      default:
        return null;
    }
  };

  return (
    <div className="bg-slate-900/50 backdrop-blur-sm rounded-2xl p-6 border border-slate-700/50">
      <div className="flex items-center justify-between mb-6">
        <h3 className="text-xl font-semibold text-white">Feature Extraction Pipeline</h3>
        <button
          onClick={() => setIsPlaying(!isPlaying)}
          className="px-3 py-1 rounded-lg bg-slate-700 hover:bg-slate-600 text-sm text-white transition-colors"
        >
          {isPlaying ? "Pause" : "Play"}
        </button>
      </div>

      <div className="flex items-center justify-between mb-6 relative">
        <div className="absolute top-1/2 left-0 right-0 h-0.5 bg-slate-700 -translate-y-1/2" />
        <motion.div
          className="absolute top-1/2 left-0 h-0.5 bg-gradient-to-r from-red-500 to-red-400 -translate-y-1/2"
          initial={{ width: "0%" }}
          animate={{ width: `${(currentStep / (steps.length - 1)) * 100}%` }}
          transition={{ duration: 0.5 }}
        />
        {steps.map((step, index) => (
          <motion.div
            key={step.id}
            className="relative z-10 flex flex-col items-center"
            animate={{
              scale: currentStep === index ? 1.1 : 1,
            }}
          >
            <motion.div
              className={`w-10 h-10 rounded-full flex items-center justify-center text-white text-sm font-bold transition-all duration-300 ${
                index <= currentStep
                  ? `bg-gradient-to-br ${step.color}`
                  : "bg-slate-700"
              }`}
              animate={{
                boxShadow: currentStep === index ? "0 0 20px rgba(239, 68, 68, 0.5)" : "none",
              }}
            >
              {index + 1}
            </motion.div>
            <span className={`text-xs mt-2 whitespace-nowrap ${
              index <= currentStep ? "text-white" : "text-slate-500"
            }`}>
              {step.title.split(" ")[0]}
            </span>
          </motion.div>
        ))}
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={currentStep}
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -20 }}
          transition={{ duration: 0.3 }}
          className="bg-slate-800/50 rounded-xl p-4"
        >
          <div className="flex items-center gap-3 mb-4">
            <div className={`p-2 rounded-lg bg-gradient-to-br ${steps[currentStep].color}`}>
              <svg className="w-5 h-5 text-white" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d={steps[currentStep].icon} />
              </svg>
            </div>
            <div>
              <h4 className="text-white font-semibold">{steps[currentStep].title}</h4>
              <p className="text-slate-400 text-sm">{steps[currentStep].description}</p>
            </div>
          </div>

          <div className="bg-slate-900/50 rounded-lg p-4">
            {renderVisualization()}
          </div>
        </motion.div>
      </AnimatePresence>

      <div className="flex justify-center gap-2 mt-4">
        {steps.map((_, index) => (
          <button
            key={index}
            onClick={() => setCurrentStep(index)}
            className={`w-2 h-2 rounded-full transition-all ${
              index === currentStep ? "bg-red-500 w-6" : "bg-slate-600 hover:bg-slate-500"
            }`}
          />
        ))}
      </div>
    </div>
  );
}
