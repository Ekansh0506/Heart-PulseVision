"use client";

import { motion } from "framer-motion";
import dynamic from "next/dynamic";
import { ArrowRight, Activity, Award } from "lucide-react";

// Dynamically import ThreeHeart to prevent SSR issues
const ThreeHeart = dynamic(() => import("./ThreeHeart").then((mod) => mod.ThreeHeart), {
  ssr: false,
  loading: () => <div className="w-full h-full min-h-[400px] flex items-center justify-center bg-sky-500/5 rounded-full animate-pulse" />
});

export function Hero() {
  return (
    <section className="relative min-h-screen flex flex-col items-center justify-center pt-20 overflow-hidden bg-slate-950">
      {/* Dynamic Background */}
      <div className="absolute top-0 left-0 w-full h-full opacity-30 pointer-events-none">
        <div className="absolute top-[-10%] left-[-10%] w-[50%] h-[50%] bg-sky-600 rounded-full blur-[180px]" />
        <div className="absolute bottom-[-10%] right-[-10%] w-[50%] h-[50%] bg-indigo-600 rounded-full blur-[180px]" />
      </div>
      
      <div className="container mx-auto px-6 relative z-10 grid lg:grid-cols-2 gap-16 items-center">
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, ease: "easeOut" }}
        >
          <div className="inline-flex items-center gap-3 px-4 py-2 rounded-full bg-sky-500/10 border border-sky-500/20 text-sky-400 text-xs font-bold uppercase tracking-[0.2em] mb-8">
            <Award className="w-4 h-4" />
            <span>Biomedical AI Research Prototype</span>
          </div>
          
          <h1 className="text-7xl lg:text-9xl font-black tracking-tighter mb-8 leading-[0.9]">
            Pulse<span className="text-sky-500">Vision</span>
          </h1>
          
          <h2 className="text-2xl lg:text-3xl font-light text-slate-300 mb-10 leading-relaxed max-w-2xl border-l-4 border-sky-500 pl-6">
            Autonomous Classification of Heart Sound Signals (PCG) using Multi-Domain Feature Extraction & Machine Learning.
          </h2>
          
          <div className="flex flex-wrap gap-6">
            <button 
              onClick={() => document.getElementById('analysis')?.scrollIntoView({ behavior: 'smooth' })}
              className="px-10 py-5 rounded-2xl bg-sky-500 hover:bg-sky-600 text-white font-bold transition-all flex items-center gap-3 scale-100 hover:scale-105 active:scale-95 glow-blue shadow-2xl shadow-sky-500/40"
            >
              Initialize System <ArrowRight className="w-5 h-5" />
            </button>
            <button 
              onClick={() => document.getElementById('pipeline')?.scrollIntoView({ behavior: 'smooth' })}
              className="px-10 py-5 rounded-2xl glass hover:bg-white/5 text-white font-bold transition-all border border-white/10 hover:border-white/20"
            >
              Methodology
            </button>
          </div>

          <div className="mt-12 flex gap-8 items-center text-slate-500 text-sm font-medium uppercase tracking-widest">
            <div className="flex flex-col">
              <span className="text-white text-lg font-bold">SVM</span>
              <span>Classifier</span>
            </div>
            <div className="w-[1px] h-8 bg-white/10" />
            <div className="flex flex-col">
              <span className="text-white text-lg font-bold">MFCC</span>
              <span>Extraction</span>
            </div>
            <div className="w-[1px] h-8 bg-white/10" />
            <div className="flex flex-col">
              <span className="text-white text-lg font-bold">DWT</span>
              <span>Denoising</span>
            </div>
          </div>
        </motion.div>
        
        <motion.div
          initial={{ opacity: 0, scale: 0.9 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 1.2, delay: 0.2 }}
          className="relative h-[600px]"
        >
          <ThreeHeart status="idle" />
          
          {/* Signal Waveform Decoration */}
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-full h-full pointer-events-none">
            <svg className="w-full h-full opacity-20" viewBox="0 0 400 400">
              <circle cx="200" cy="200" r="150" fill="none" stroke="currentColor" strokeWidth="0.5" className="text-sky-500 animate-pulse" />
              <circle cx="200" cy="200" r="180" fill="none" stroke="currentColor" strokeWidth="0.2" className="text-sky-400" />
            </svg>
          </div>
        </motion.div>
      </div>
      
      {/* Scroll Indicator */}
      <motion.div
        animate={{ y: [0, 10, 0] }}
        transition={{ duration: 2, repeat: Infinity }}
        className="absolute bottom-12 left-1/2 -translate-x-1/2 flex flex-col items-center gap-3 text-slate-500"
      >
        <span className="text-[10px] font-bold uppercase tracking-[0.3em]">Explore Neural Pipeline</span>
        <div className="w-[1px] h-16 bg-gradient-to-b from-sky-500 to-transparent" />
      </motion.div>
    </section>
  );
}
