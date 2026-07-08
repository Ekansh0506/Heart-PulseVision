"use client";

import { motion } from "framer-motion";
import { Activity, Cpu, Database, PieChart } from "lucide-react";
import Link from "next/link";

export function Navbar() {
  return (
    <motion.nav
      initial={{ y: -100 }}
      animate={{ y: 0 }}
      className="fixed top-0 left-0 right-0 z-50 flex justify-center p-6"
    >
      <div className="glass px-8 py-3 rounded-2xl flex items-center gap-8 shadow-2xl">
        <Link href="/" className="flex items-center gap-2 font-bold text-xl tracking-tighter">
          <Activity className="w-6 h-6 text-sky-500" />
          <span>PulseVision</span>
        </Link>
        
        <div className="h-6 w-[1px] bg-white/10" />
        
        <div className="flex items-center gap-6 text-sm font-medium text-slate-400">
          <button onClick={() => document.getElementById('pipeline')?.scrollIntoView({ behavior: 'smooth' })} className="hover:text-white transition-colors flex items-center gap-2">
            <Cpu className="w-4 h-4" /> Pipeline
          </button>
          <button onClick={() => document.getElementById('analysis')?.scrollIntoView({ behavior: 'smooth' })} className="hover:text-white transition-colors flex items-center gap-2">
            <PieChart className="w-4 h-4" /> Analysis
          </button>
          <button className="hover:text-white transition-colors flex items-center gap-2 text-sky-400">
            <Database className="w-4 h-4" /> Dataset
          </button>
        </div>
      </div>
    </motion.nav>
  );
}
