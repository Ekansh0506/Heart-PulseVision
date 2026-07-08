"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import dynamic from "next/dynamic";
import { ClassificationTool } from "./ClassificationTool";
import { ResearchMetrics } from "./ResearchMetrics";
import { TrainingPanel } from "./TrainingPanel";
import { ShieldCheck, Zap, Info } from "lucide-react";
import type { HeartStatus } from "./ThreeHeart";
import { MODEL_METRICS } from "../lib/constants";

const ThreeHeart = dynamic(() => import("./ThreeHeart").then((mod) => mod.ThreeHeart), {
  ssr: false,
  loading: () => <div className="w-full h-full min-h-[400px] flex items-center justify-center bg-sky-500/5 rounded-full animate-pulse" />
});

export function AnalysisView() {
  const [status, setStatus] = useState<HeartStatus>("idle");

  return (
    <section id="analysis" className="min-h-screen py-32 relative overflow-hidden bg-black">
      {/* Background elements */}
      <div className="absolute top-0 left-0 w-full h-full opacity-20 pointer-events-none">
        <div className="absolute top-1/4 left-1/4 w-96 h-96 bg-sky-500 rounded-full blur-[150px]" />
        <div className="absolute bottom-1/4 right-1/4 w-96 h-96 bg-purple-500 rounded-full blur-[150px]" />
      </div>

      <div className="container mx-auto px-6 relative z-10">
        <div className="grid lg:grid-cols-2 gap-16 items-center mb-20">
          <motion.div
            initial={{ opacity: 0, x: -30 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true }}
          >
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-sky-500/10 border border-sky-500/20 text-sky-400 text-xs font-bold uppercase tracking-widest mb-6">
              <Info className="w-4 h-4" />
              <span>Real-time Neural Analysis</span>
            </div>
            
            <h2 className="text-5xl font-bold mb-6 tracking-tight leading-tight">
              Immersive <span className="text-sky-500">Diagnostic</span> Experience
            </h2>
            
            <p className="text-slate-400 text-lg mb-8 leading-relaxed max-w-lg">
              PulseVision transforms raw acoustic signals into structured diagnostic data. 
              Upload a heart sound recording below to see the AI processing pipeline in action.
            </p>
            
            <div className="grid grid-cols-2 gap-6">
              <div className="glass-card p-6 rounded-2xl border border-white/5">
                <ShieldCheck className="w-8 h-8 text-emerald-400 mb-3" />
                <div className="text-3xl font-bold text-white">{MODEL_METRICS.recall.toFixed(2)}</div>
                <div className="text-xs text-slate-500 uppercase font-bold tracking-widest">Sensitivity</div>
              </div>
              <div className="glass-card p-6 rounded-2xl border border-white/5">
                <Zap className="w-8 h-8 text-amber-400 mb-3" />
                <div className="text-3xl font-bold text-white">{MODEL_METRICS.f1Score.toFixed(2)}</div>
                <div className="text-xs text-slate-500 uppercase font-bold tracking-widest">F1-Score</div>
              </div>
            </div>
          </motion.div>

          <div className="relative aspect-square">
            <div className={`absolute inset-0 rounded-full blur-[100px] transition-colors duration-1000 ${
              status === 'normal' ? 'bg-emerald-500/20' : 
              status === 'abnormal' ? 'bg-rose-500/20' : 
              'bg-sky-500/10'
            }`} />
            <ThreeHeart status={status} />
            
            <AnimatePresence>
              {status !== "idle" && (
                <motion.div
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  className="absolute top-0 right-0 glass-card px-6 py-3 rounded-full border border-white/10"
                >
                  <span className="text-sm font-bold uppercase tracking-tighter flex items-center gap-2">
                    <div className={`w-2 h-2 rounded-full animate-pulse ${
                      status === 'normal' ? 'bg-emerald-500' : 
                      status === 'abnormal' ? 'bg-rose-500' : 'bg-white'
                    }`} />
                    System State: {status}
                  </span>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>

        <motion.div
          initial={{ opacity: 0, y: 40 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
        >
          <ClassificationTool onStatusChange={setStatus} />
        </motion.div>

        {/* Training Panel */}
        <motion.div
          initial={{ opacity: 0, y: 40 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="mt-12"
        >
          <TrainingPanel />
        </motion.div>

        {/* Research Metrics Section */}
        <ResearchMetrics />
      </div>
    </section>
  );
}
