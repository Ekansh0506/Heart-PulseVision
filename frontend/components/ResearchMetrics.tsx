"use client";

import { motion } from "framer-motion";
import { MODEL_METRICS, CONFUSION_MATRIX } from "../lib/constants";

export function ResearchMetrics() {
  const metrics = [
    { label: "Accuracy", value: `${(MODEL_METRICS.accuracy * 100).toFixed(1)}%`, color: "sky" },
    { label: "Precision", value: MODEL_METRICS.precision.toFixed(2), color: "indigo" },
    { label: "Recall (Sensitivity)", value: MODEL_METRICS.recall.toFixed(2), color: "emerald" },
    { label: "F1-Score", value: MODEL_METRICS.f1Score.toFixed(2), color: "amber" },
  ];

  return (
    <div className="mt-20">
      <h3 className="text-2xl font-bold mb-10 text-center uppercase tracking-widest text-slate-500">Validation Results</h3>
      <div className="grid md:grid-cols-4 gap-8">
        {metrics.map((m, i) => (
            <motion.div
              key={i}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              transition={{ delay: i * 0.1 }}
              className="glass-card p-8 rounded-3xl border border-white/5 text-center"
            >
              <div className={`text-4xl font-black mb-2 ${
                m.color === 'sky' ? 'text-sky-500' :
                m.color === 'indigo' ? 'text-indigo-500' :
                m.color === 'emerald' ? 'text-emerald-500' :
                'text-amber-500'
              }`}>{m.value}</div>
              <div className="text-xs text-slate-500 uppercase font-bold tracking-widest">{m.label}</div>
            </motion.div>

        ))}
      </div>

      <div className="mt-12 max-w-2xl mx-auto glass-card p-8 rounded-3xl border border-white/5">
        <h4 className="text-sm font-bold uppercase tracking-[0.2em] text-slate-500 mb-8 text-center">Confusion Matrix</h4>
        <div className="grid grid-cols-3 gap-4 text-center">
          <div />
          <div className="text-xs font-bold text-slate-500 uppercase">Predicted Normal</div>
          <div className="text-xs font-bold text-slate-500 uppercase">Predicted Abnormal</div>
          
          <div className="text-xs font-bold text-slate-500 uppercase flex items-center justify-end">Actual Normal</div>
          <div className="bg-emerald-500/20 p-6 rounded-xl border border-emerald-500/30 text-emerald-400 font-bold">{CONFUSION_MATRIX.trueNormal}</div>
          <div className="bg-slate-800/50 p-6 rounded-xl border border-white/5 text-slate-500 font-bold">{CONFUSION_MATRIX.falseAbnormal}</div>

          <div className="text-xs font-bold text-slate-500 uppercase flex items-center justify-end">Actual Abnormal</div>
          <div className="bg-slate-800/50 p-6 rounded-xl border border-white/5 text-slate-500 font-bold">{CONFUSION_MATRIX.falseNormal}</div>
          <div className="bg-rose-500/20 p-6 rounded-xl border border-rose-500/30 text-rose-400 font-bold">{CONFUSION_MATRIX.trueAbnormal}</div>
        </div>
      </div>
    </div>
  );
}
