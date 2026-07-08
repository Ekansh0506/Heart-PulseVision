"use client";

import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import dynamic from "next/dynamic";
import { 
  Heart, 
  Play, 
  Pause, 
  RotateCcw, 
  Activity, 
  Waves, 
  Cpu, 
  BarChart3, 
  CheckCircle2,
  ArrowRight,
  Zap,
  Database,
  Brain,
  FileAudio,
  Filter,
  Layers,
  Target
} from "lucide-react";

import { SketchfabHeart } from "./SketchfabHeart";
import { SyncedWaveformVisualization } from "./SyncedWaveformVisualization";
import { FeatureExtractionVisualization } from "./FeatureExtractionVisualization";
import { NeuralNetworkVisualization } from "./NeuralNetworkVisualization";
import { MODEL_METRICS } from "../lib/constants";

const anatomyInfo = [
  {
    title: "Left Ventricle",
    description: "The main pumping chamber with thick muscular walls that sends oxygenated blood throughout the body via the aorta",
    color: "text-red-400",
    icon: Heart,
  },
  {
    title: "Right Ventricle",
    description: "Pumps deoxygenated blood to the lungs through the pulmonary artery for gas exchange",
    color: "text-red-300",
    icon: Activity,
  },
  {
    title: "Aorta",
    description: "The largest artery in the body, arising from the left ventricle and distributing oxygenated blood",
    color: "text-red-500",
    icon: Zap,
  },
  {
    title: "Coronary Arteries",
    description: "Supply blood to the heart muscle itself, visible on the surface of the heart",
    color: "text-rose-400",
    icon: Waves,
  },
  {
    title: "Vena Cava",
    description: "Superior and inferior veins that return deoxygenated blood to the right atrium",
    color: "text-blue-400",
    icon: Database,
  },
];

const pipelineSteps = [
  {
    id: 1,
    title: "Audio Input",
    subtitle: "PCG Recording",
    description: "Heart sound (PCG) signal is recorded using digital stethoscope at 2000Hz sampling rate",
    icon: FileAudio,
    color: "from-blue-500 to-cyan-500",
    details: ["WAV/MP3 format", "2000Hz sample rate", "16-bit depth", "5-30 second recordings"]
  },
  {
    id: 2,
    title: "Preprocessing",
    subtitle: "Signal Cleaning",
    description: "Remove noise, normalize amplitude, apply bandpass filter (25-400Hz) to isolate heart sounds",
    icon: Filter,
    color: "from-purple-500 to-pink-500",
    details: ["Bandpass filter (25-400Hz)", "Noise reduction", "Amplitude normalization", "DC offset removal"]
  },
  {
    id: 3,
    title: "Feature Extraction",
    subtitle: "MFCC Analysis",
    description: "Extract 20 MFCC coefficients, spectral features, and temporal characteristics from PCG signal",
    icon: Layers,
    color: "from-orange-500 to-red-500",
    details: ["20 MFCC coefficients", "Spectral centroid", "Zero-crossing rate", "RMS energy"]
  },
  {
    id: 4,
    title: "ML Classification",
    subtitle: "Neural Network",
    description: "Deep learning model processes features through multiple layers for pattern recognition",
    icon: Brain,
    color: "from-green-500 to-emerald-500",
    details: ["Dense neural network", "Dropout regularization", "Softmax output", "Binary classification"]
  },
  {
    id: 5,
    title: "Result Output",
    subtitle: "Diagnosis",
    description: "Model outputs Normal/Abnormal classification with confidence score and detailed analysis",
    icon: Target,
    color: "from-red-500 to-rose-500",
    details: ["Normal/Abnormal label", "Confidence percentage", "Risk assessment", "Recommendation"]
  },
];

function MLPipelineAnimation() {
  const [activeStep, setActiveStep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);

  useEffect(() => {
    if (!isPlaying) return;
    
    const interval = setInterval(() => {
      setActiveStep((prev) => (prev + 1) % pipelineSteps.length);
    }, 3000);

    return () => clearInterval(interval);
  }, [isPlaying]);

  return (
    <div className="space-y-8">
      <div className="flex items-center justify-between mb-6">
        <h3 className="text-xl font-bold text-white flex items-center gap-3">
          <Cpu className="w-5 h-5 text-red-500" />
          ML Pipeline Workflow
        </h3>
        <button
          onClick={() => setIsPlaying(!isPlaying)}
          className="glass-card px-3 py-2 rounded-lg border border-white/10 hover:border-red-500/50 transition-all"
        >
          {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
        </button>
      </div>

      <div className="relative">
        <div className="absolute left-6 top-0 bottom-0 w-0.5 bg-gradient-to-b from-blue-500 via-purple-500 to-red-500 opacity-30" />
        
        {pipelineSteps.map((step, idx) => (
          <motion.div
            key={step.id}
            initial={{ opacity: 0, x: -20 }}
            animate={{ 
              opacity: 1, 
              x: 0,
              scale: activeStep === idx ? 1.02 : 1,
            }}
            transition={{ delay: idx * 0.1, duration: 0.3 }}
            className={`relative pl-14 pb-6 transition-all duration-300 ${
              activeStep === idx ? "opacity-100" : "opacity-60"
            }`}
          >
            <motion.div 
              className={`absolute left-0 w-12 h-12 rounded-xl bg-gradient-to-br ${step.color} flex items-center justify-center shadow-lg`}
              animate={{
                scale: activeStep === idx ? [1, 1.1, 1] : 1,
                boxShadow: activeStep === idx 
                  ? "0 0 20px rgba(239, 68, 68, 0.5)" 
                  : "0 0 0px rgba(239, 68, 68, 0)"
              }}
              transition={{ duration: 0.5, repeat: activeStep === idx ? Infinity : 0, repeatDelay: 1 }}
            >
              <step.icon className="w-6 h-6 text-white" />
            </motion.div>

            <motion.div 
              className={`glass-card p-4 rounded-xl border transition-all duration-300 ${
                activeStep === idx 
                  ? "border-red-500/40 bg-red-500/5" 
                  : "border-white/5"
              }`}
            >
              <div className="flex items-start justify-between mb-2">
                <div>
                  <h4 className="font-bold text-white">{step.title}</h4>
                  <span className="text-xs text-red-400">{step.subtitle}</span>
                </div>
                {activeStep === idx && (
                  <motion.div
                    initial={{ scale: 0 }}
                    animate={{ scale: 1 }}
                    className="w-6 h-6 rounded-full bg-green-500/20 flex items-center justify-center"
                  >
                    <CheckCircle2 className="w-4 h-4 text-green-400" />
                  </motion.div>
                )}
              </div>
              <p className="text-sm text-slate-400 mb-3">{step.description}</p>
              
                <div className="min-h-[100px]">
                  <AnimatePresence mode="wait">
                    {activeStep === idx && (
                      <motion.div
                        key={idx}
                        initial={{ opacity: 0, height: 0 }}
                        animate={{ opacity: 1, height: "auto" }}
                        exit={{ opacity: 0, height: 0 }}
                        className="overflow-hidden"
                      >
                        <div className="grid grid-cols-2 gap-2 pt-2 border-t border-white/5">
                          {step.details.map((detail, i) => (
                            <motion.div
                              key={i}
                              initial={{ opacity: 0, y: 10 }}
                              animate={{ opacity: 1, y: 0 }}
                              transition={{ delay: i * 0.1 }}
                              className="flex items-center gap-2 text-xs text-slate-500"
                            >
                              <div className="w-1.5 h-1.5 rounded-full bg-red-500" />
                              {detail}
                            </motion.div>
                          ))}
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
            </motion.div>

            {idx < pipelineSteps.length - 1 && (
              <motion.div
                className="absolute left-5 -bottom-1"
                animate={{ 
                  y: activeStep === idx ? [0, 3, 0] : 0,
                  opacity: activeStep === idx ? 1 : 0.3
                }}
                transition={{ duration: 0.5, repeat: activeStep === idx ? Infinity : 0 }}
              >
                <ArrowRight className="w-4 h-4 text-red-500 rotate-90" />
              </motion.div>
            )}
          </motion.div>
        ))}
      </div>

      <div className="flex gap-2 justify-center pt-4">
        {pipelineSteps.map((_, idx) => (
          <button
            key={idx}
            onClick={() => setActiveStep(idx)}
            className={`h-2 rounded-full transition-all duration-300 ${
              activeStep === idx 
                ? "w-8 bg-red-500" 
                : "w-2 bg-white/20 hover:bg-white/40"
            }`}
          />
        ))}
      </div>
    </div>
  );
}

function HeartCycleExplanation() {
  const [phase, setPhase] = useState(0);

  useEffect(() => {
    const interval = setInterval(() => {
      setPhase((prev) => (prev + 1) % 4);
    }, 2500);
    return () => clearInterval(interval);
  }, []);

  const phases = [
    {
      name: "Atrial Systole",
      description: "Atria contract, pushing blood into ventricles through AV valves",
      color: "text-blue-400",
      bgColor: "bg-blue-500/10",
      borderColor: "border-blue-500/30",
    },
    {
      name: "Isovolumetric Contraction",
      description: "Ventricles begin contracting with all valves closed, pressure builds",
      color: "text-purple-400",
      bgColor: "bg-purple-500/10",
      borderColor: "border-purple-500/30",
    },
    {
      name: "Ventricular Ejection (S1)",
      description: "Ventricles eject blood through aortic and pulmonary valves - 'Lub' sound",
      color: "text-red-400",
      bgColor: "bg-red-500/10",
      borderColor: "border-red-500/30",
    },
    {
      name: "Diastole (S2)",
      description: "Heart relaxes, semilunar valves close creating 'Dub' sound, ventricles fill",
      color: "text-green-400",
      bgColor: "bg-green-500/10",
      borderColor: "border-green-500/30",
    },
  ];

  return (
    <div className="space-y-4">
      <h3 className="text-xl font-bold text-white mb-4 flex items-center gap-3">
        <Activity className="w-5 h-5 text-red-500" />
        Cardiac Cycle Phases
      </h3>
      
      {phases.map((p, idx) => (
        <motion.div
          key={idx}
          animate={{
            scale: phase === idx ? 1.02 : 1,
            opacity: phase === idx ? 1 : 0.5,
          }}
          className={`glass-card p-4 rounded-xl border transition-all duration-500 ${
            phase === idx ? p.borderColor + " " + p.bgColor : "border-white/5"
          }`}
        >
          <div className="flex items-center gap-3">
            <div className={`w-8 h-8 rounded-lg flex items-center justify-center ${
              phase === idx ? p.bgColor : "bg-white/5"
            }`}>
              <span className={`font-bold ${phase === idx ? p.color : "text-slate-500"}`}>
                {idx + 1}
              </span>
            </div>
            <div>
              <h4 className={`font-bold ${phase === idx ? p.color : "text-slate-400"}`}>
                {p.name}
              </h4>
              <p className="text-xs text-slate-500">{p.description}</p>
            </div>
          </div>
        </motion.div>
      ))}
    </div>
  );
}

export function AnimationSection() {
  const [heartRate] = useState(72);

  return (
    <section
      id="animation"
      className="py-32 bg-gradient-to-b from-black via-slate-950 to-black relative overflow-hidden"
    >
      <div className="absolute inset-0 pointer-events-none">
        <div className="absolute top-1/4 left-1/4 w-[500px] h-[500px] bg-red-600/10 rounded-full blur-[150px]" />
        <div className="absolute bottom-1/4 right-1/4 w-[400px] h-[400px] bg-rose-600/10 rounded-full blur-[120px]" />
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[600px] h-[600px] bg-red-900/5 rounded-full blur-[200px]" />
      </div>

      <div className="container mx-auto px-6 relative z-10">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="text-center mb-16"
        >
          <div className="inline-flex items-center gap-3 px-4 py-2 rounded-full bg-red-500/10 border border-red-500/20 text-red-400 text-xs font-bold uppercase tracking-[0.2em] mb-6">
            <Heart className="w-4 h-4" />
            <span>Interactive 3D Visualization</span>
          </div>
          <h2 className="text-5xl lg:text-6xl font-bold mb-6">
            Anatomical <span className="text-red-500">Heart</span> Model
          </h2>
          <p className="text-slate-400 text-lg max-w-3xl mx-auto">
            Explore a medically accurate 3D human heart featuring all four chambers, 
            major blood vessels, coronary arteries, and heart valves. Observe the cardiac 
            cycle and understand how PCG signals correlate with physical heart activity.
          </p>
        </motion.div>

        <div className="grid lg:grid-cols-3 gap-8 items-start mb-12">
          <motion.div
            initial={{ opacity: 0, x: -30 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true }}
            className="space-y-4"
          >
            <h3 className="text-xl font-bold text-white mb-6 flex items-center gap-3">
              <Activity className="w-5 h-5 text-red-500" />
              Heart Anatomy
            </h3>
            {anatomyInfo.map((item, idx) => (
              <motion.div
                key={idx}
                initial={{ opacity: 0, x: -20 }}
                whileInView={{ opacity: 1, x: 0 }}
                transition={{ delay: idx * 0.1 }}
                viewport={{ once: true }}
                className="glass-card p-4 rounded-2xl border border-white/5 hover:border-red-500/30 transition-all group"
              >
                <div className="flex items-start gap-3">
                  <div className="w-8 h-8 rounded-lg bg-red-500/10 flex items-center justify-center shrink-0">
                    <item.icon className={`w-4 h-4 ${item.color}`} />
                  </div>
                  <div>
                    <h4 className={`font-bold mb-1 ${item.color}`}>{item.title}</h4>
                    <p className="text-sm text-slate-500">{item.description}</p>
                  </div>
                </div>
              </motion.div>
            ))}
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            whileInView={{ opacity: 1, scale: 1 }}
            viewport={{ once: true }}
            className="lg:col-span-1 relative"
          >
            <div className="relative h-[600px] rounded-3xl overflow-hidden border border-white/5 bg-gradient-to-b from-red-950/10 to-black">
              <SketchfabHeart />

              <div className="absolute bottom-4 left-4 right-4 flex items-center justify-between">
                <div className="glass-card px-4 py-2 rounded-xl border border-white/10">
                  <div className="flex items-center gap-2">
                    <div className="w-3 h-3 rounded-full bg-red-500 animate-pulse" />
                    <span className="text-sm font-bold text-white">
                      {heartRate} BPM
                    </span>
                  </div>
                </div>
              </div>

              <div className="absolute top-4 left-4 glass-card px-3 py-2 rounded-lg border border-white/10">
                <span className="text-xs text-slate-400 uppercase tracking-wider">
                  Drag to rotate • Scroll to zoom
                </span>
              </div>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, x: 30 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true }}
          >
            <HeartCycleExplanation />
          </motion.div>
        </div>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-20"
        >
          <SyncedWaveformVisualization />
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 30 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mb-20"
        >
          <div className="text-center mb-12">
            <div className="inline-flex items-center gap-3 px-4 py-2 rounded-full bg-purple-500/10 border border-purple-500/20 text-purple-400 text-xs font-bold uppercase tracking-[0.2em] mb-6">
              <Brain className="w-4 h-4" />
              <span>How It Works</span>
            </div>
            <h2 className="text-4xl lg:text-5xl font-bold mb-4">
              ML Model <span className="text-red-500">Pipeline</span>
            </h2>
            <p className="text-slate-400 max-w-2xl mx-auto">
              See how our machine learning model processes heart sounds from raw audio 
              to final classification in real-time
            </p>
          </div>

          <div className="grid lg:grid-cols-2 gap-8 mb-12">
            <FeatureExtractionVisualization />
            <NeuralNetworkVisualization />
          </div>

          <div className="grid lg:grid-cols-2 gap-8">
            <MLPipelineAnimation />
            
            <div className="space-y-6">
              <div className="glass-card p-6 rounded-2xl border border-red-500/20 bg-red-500/5">
                <h4 className="text-white font-bold mb-3 flex items-center gap-2">
                  <BarChart3 className="w-5 h-5 text-red-500" />
                  Model Performance
                </h4>
                <div className="grid grid-cols-2 gap-4">
                    {[
                      { label: "Accuracy", value: `${(MODEL_METRICS.accuracy * 100).toFixed(1)}%`, color: "text-sky-400" },
                      { label: "Sensitivity", value: MODEL_METRICS.recall.toFixed(2), color: "text-emerald-400" },
                      { label: "Precision", value: MODEL_METRICS.precision.toFixed(2), color: "text-indigo-400" },
                      { label: "F1 Score", value: MODEL_METRICS.f1Score.toFixed(2), color: "text-amber-400" },
                    ].map((metric, idx) => (
                    <div key={idx} className="text-center p-3 bg-black/20 rounded-xl">
                      <div className={`text-2xl font-black ${metric.color}`}>
                        {metric.value}
                      </div>
                      <div className="text-xs text-slate-500 uppercase tracking-wider">
                        {metric.label}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="glass-card p-6 rounded-2xl border border-white/5">
                <h4 className="text-white font-bold mb-3">Technical Specifications</h4>
                <div className="space-y-2 text-sm">
                  {[
                    "Dataset: PhysioNet/CinC Challenge 2016",
                    "Model: Deep Neural Network (4 layers)",
                    "Features: 20 MFCC + Spectral Features",
                    "Training: 3,000+ labeled recordings",
                    "Inference Time: < 100ms",
                  ].map((spec, idx) => (
                    <div key={idx} className="flex items-center gap-2 text-slate-400">
                      <CheckCircle2 className="w-4 h-4 text-green-500" />
                      {spec}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="grid md:grid-cols-2 gap-6 mb-16"
        >
          <div className="glass-card p-6 rounded-2xl border border-white/5">
            <h4 className="text-red-400 font-bold mb-2 flex items-center gap-2">
              <Heart className="w-5 h-5" />
              S1 - First Heart Sound
            </h4>
            <p className="text-sm text-slate-400 mb-3">
              &quot;Lub&quot; - Produced by closure of mitral and tricuspid valves
              during ventricular systole. Lower frequency (25-45Hz), longer duration.
            </p>
            <div className="h-16 bg-slate-900 rounded-lg overflow-hidden">
              <svg viewBox="0 0 200 60" className="w-full h-full">
                <path
                  d="M0,30 L15,30 L20,10 L25,50 L30,5 L35,55 L40,15 L45,45 L50,30 L70,30"
                  fill="none"
                  stroke="#ef4444"
                  strokeWidth="2.5"
                />
                <text x="75" y="35" fill="#ef4444" fontSize="10">S1</text>
                <path
                  d="M85,30 L100,30 L105,20 L110,40 L115,30 L200,30"
                  fill="none"
                  stroke="#ef4444"
                  strokeWidth="2"
                  opacity="0.5"
                />
              </svg>
            </div>
          </div>

          <div className="glass-card p-6 rounded-2xl border border-white/5">
            <h4 className="text-red-400 font-bold mb-2 flex items-center gap-2">
              <Heart className="w-5 h-5" />
              S2 - Second Heart Sound
            </h4>
            <p className="text-sm text-slate-400 mb-3">
              &quot;Dub&quot; - Produced by closure of aortic and pulmonary valves
              during ventricular diastole. Higher frequency (50-70Hz), shorter duration.
            </p>
            <div className="h-16 bg-slate-900 rounded-lg overflow-hidden">
              <svg viewBox="0 0 200 60" className="w-full h-full">
                <path
                  d="M0,30 L60,30 L65,20 L70,40 L75,10 L80,50 L85,30 L100,30"
                  fill="none"
                  stroke="#f97316"
                  strokeWidth="2"
                  opacity="0.5"
                />
                <text x="105" y="35" fill="#f97316" fontSize="10">S2</text>
                <path
                  d="M115,30 L130,30 L135,15 L140,45 L145,8 L150,52 L155,30 L200,30"
                  fill="none"
                  stroke="#f97316"
                  strokeWidth="2.5"
                />
              </svg>
            </div>
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="grid grid-cols-2 md:grid-cols-4 gap-4"
        >
          {[
            { label: "Chambers", value: "4", desc: "2 Atria + 2 Ventricles", color: "text-red-400" },
            { label: "Valves", value: "4", desc: "2 AV + 2 Semilunar", color: "text-rose-400" },
            { label: "Beats/Day", value: "100K+", desc: "~72 BPM average", color: "text-red-300" },
            { label: "Blood Flow", value: "5L/min", desc: "At rest", color: "text-red-500" },
          ].map((stat, idx) => (
            <motion.div
              key={idx}
              initial={{ opacity: 0, scale: 0.9 }}
              whileInView={{ opacity: 1, scale: 1 }}
              transition={{ delay: idx * 0.1 }}
              viewport={{ once: true }}
              className="glass-card p-6 rounded-2xl border border-white/5 text-center hover:border-red-500/30 transition-all"
            >
              <div className={`text-4xl font-black ${stat.color}`}>
                {stat.value}
              </div>
              <div className="text-sm text-white font-medium mt-1">
                {stat.label}
              </div>
              <div className="text-xs text-slate-500 mt-1">
                {stat.desc}
              </div>
            </motion.div>
          ))}
        </motion.div>
      </div>
    </section>
  );
}
