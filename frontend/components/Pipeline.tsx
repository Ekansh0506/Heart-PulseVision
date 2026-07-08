"use client";

import { motion, useScroll, useTransform } from "framer-motion";
import { useRef } from "react";
import { Activity, Filter, Search, Brain, CheckCircle, Database, ShieldAlert } from "lucide-react";

const steps = [
  {
    step: "01",
    title: "Signal Acquisition",
    subtitle: "Digital Phonocardiography",
    desc: "Raw heart sounds are captured via electronic stethoscopes or high-fidelity datasets. The signal represents acoustic energy from valve closures and hemodynamics.",
    icon: Activity,
    details: ["2000Hz Sample Rate", "Mono Channel", "16-bit Depth"]
  },
  {
    step: "02",
    title: "Preprocessing",
    subtitle: "Denoising & Normalization",
    desc: "Application of 4th-order Butterworth Bandpass filters (20-400Hz) to remove physiological artifacts, lung sounds, and ambient environmental noise.",
    icon: Filter,
    details: ["Noise Suppression", "Amplitude Scaling", "Windowing"]
  },
  {
    step: "03",
    title: "Feature Extraction",
    subtitle: "Multi-Domain Analysis",
    desc: "Conversion of temporal signals into informative feature vectors. We extract MFCCs for spectral characteristics and DWT coefficients for transient detection.",
    icon: Search,
    details: ["MFCC / Spectrogram", "Wavelet Transform", "RMS Energy"]
  },
  {
    step: "04",
    title: "ML Classification",
    subtitle: "Supervised Learning Core",
    desc: "An optimized Support Vector Machine (SVM) with RBF kernel learns non-linear decision boundaries to separate Normal patterns from Abnormal pathologies.",
    icon: Brain,
    details: ["SVM / RBF Kernel", "K-Fold Validation", "Probability Map"]
  },
  {
    step: "05",
    title: "Diagnostic Output",
    subtitle: "Explainable Results",
    desc: "Final classification with a confidence score. The system provides clinical support indicators to assist medical professionals in early screening.",
    icon: CheckCircle,
    details: ["Binary Classification", "Confidence Score", "Feature Glow"]
  }
];

export function Pipeline() {
  const containerRef = useRef<HTMLDivElement>(null);
  const { scrollYProgress } = useScroll({
    target: containerRef,
    offset: ["start end", "end start"]
  });

  const pathLength = useTransform(scrollYProgress, [0, 0.8], [0, 1]);

  return (
    <section id="pipeline" ref={containerRef} className="py-40 bg-black relative">
      <div className="container mx-auto px-6">
        <div className="max-w-3xl mb-32">
          <motion.div
            initial={{ opacity: 0, x: -20 }}
            whileInView={{ opacity: 1, x: 0 }}
            className="flex items-center gap-4 text-sky-500 font-bold tracking-widest text-sm uppercase mb-4"
          >
            <Database className="w-5 h-5" />
            <span>Research Methodology</span>
          </motion.div>
          <h2 className="text-5xl lg:text-6xl font-bold mb-8">The <span className="text-sky-500">Intelligent</span> Pipeline</h2>
          <p className="text-slate-400 text-xl leading-relaxed">
            From raw acoustics to diagnostic intelligence. Our end-to-end processing pipeline ensures high sensitivity even in noisy real-world environments.
          </p>
        </div>

        <div className="relative">
          {/* Vertical Progress Line */}
          <div className="absolute left-[39px] lg:left-1/2 top-0 bottom-0 w-[2px] bg-white/5 -translate-x-1/2 hidden md:block">
            <motion.div 
              style={{ scaleY: pathLength, originY: 0 }}
              className="w-full h-full bg-sky-500 shadow-[0_0_15px_rgba(14,165,233,0.5)]" 
            />
          </div>

          <div className="space-y-32">
            {steps.map((step, idx) => (
              <motion.div
                key={idx}
                initial={{ opacity: 0, y: 50 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ margin: "-100px" }}
                className={`relative flex flex-col md:flex-row items-center gap-12 ${
                  idx % 2 === 0 ? "md:flex-row" : "md:flex-row-reverse"
                }`}
              >
                {/* Visual Connector Circle */}
                <div className="absolute left-[39px] lg:left-1/2 top-0 w-20 h-20 bg-black border-4 border-slate-900 rounded-full flex items-center justify-center -translate-x-1/2 z-20 shadow-2xl hidden md:flex">
                  <step.icon className="w-8 h-8 text-sky-500" />
                </div>

                {/* Content Card */}
                <div className={`flex-1 w-full ${idx % 2 === 0 ? "md:text-right" : "md:text-left"}`}>
                  <div className="glass-card p-10 rounded-[2.5rem] border border-white/5 hover:border-sky-500/30 transition-all group">
                    <span className="text-8xl font-black text-white/5 absolute top-4 right-8 group-hover:text-sky-500/10 transition-colors">
                      {step.step}
                    </span>
                    <h3 className="text-sky-400 font-bold mb-2 uppercase tracking-widest">{step.subtitle}</h3>
                    <h4 className="text-3xl font-bold mb-6 text-white">{step.title}</h4>
                    <p className="text-slate-400 leading-relaxed text-lg mb-8">
                      {step.desc}
                    </p>
                    <div className={`flex flex-wrap gap-3 ${idx % 2 === 0 ? "md:justify-end" : "md:justify-start"}`}>
                      {step.details.map((detail, dIdx) => (
                        <span key={dIdx} className="px-4 py-2 rounded-full bg-white/5 text-slate-300 text-xs font-bold border border-white/10">
                          {detail}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Spacer for line */}
                <div className="flex-1 hidden md:block" />
              </motion.div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
