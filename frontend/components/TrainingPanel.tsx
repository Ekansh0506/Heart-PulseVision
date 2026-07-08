"use client";

import { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { 
  Play, 
  Square, 
  Terminal, 
  CheckCircle, 
  XCircle, 
  Loader2,
  Brain,
  Database,
  Zap,
  BarChart3
} from "lucide-react";

interface TrainingLog {
  id: number;
  message: string;
  type: "info" | "success" | "error" | "progress";
  timestamp: Date;
}

interface TrainingMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  confusionMatrix: number[][];
  numSamples: number;
  numFeatures: number;
}

export function TrainingPanel() {
  const [isTraining, setIsTraining] = useState(false);
  const [logs, setLogs] = useState<TrainingLog[]>([]);
  const [progress, setProgress] = useState(0);
  const [metrics, setMetrics] = useState<TrainingMetrics | null>(null);
  const [numSamples, setNumSamples] = useState(100);
  const [modelStatus, setModelStatus] = useState<{ trained: boolean; status: string } | null>(null);
  const logsEndRef = useRef<HTMLDivElement>(null);

    const checkStatus = async () => {
    try {
      const response = await fetch("http://127.0.0.1:8000/status");
      const data = await response.json();
      setModelStatus({ trained: data.model_loaded, status: data.status });
    } catch (error) {
      console.error("Status check failed:", error);
      setModelStatus({ trained: false, status: "Offline" });
    }
  };

  useEffect(() => {
    checkStatus();
    const interval = setInterval(checkStatus, 5000);
    return () => clearInterval(interval);
  }, []);

  const scrollToBottom = () => {
    if (logsEndRef.current) {
      logsEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  };

  useEffect(() => {
    scrollToBottom();
  }, [logs]);

  const addLog = (message: string, type: TrainingLog["type"] = "info") => {
    setLogs(prev => [...prev, {
      id: Date.now() + Math.random(),
      message,
      type,
      timestamp: new Date()
    }]);
  };

  const startTraining = async () => {
    setIsTraining(true);
    setLogs([]);
    setProgress(0);
    setMetrics(null);

    addLog(`Starting training with ${numSamples === 0 ? "entire" : numSamples} dataset...`, "info");

    try {
      const response = await fetch(`http://127.0.0.1:8000/train?max_samples=${numSamples}`, {
        method: "POST",
      });

      if (!response.ok) {
        throw new Error("Training request failed");
      }

      const reader = response.body?.getReader();
      const decoder = new TextDecoder();

      if (!reader) {
        throw new Error("No response stream");
      }

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const text = decoder.decode(value);
        const lines = text.split("\n").filter(line => line.startsWith("data: "));

        for (const line of lines) {
          try {
            const data = JSON.parse(line.slice(6));
            
            if (data.type === "log") {
              addLog(data.message, data.level || "info");
            } else if (data.type === "progress") {
              setProgress(data.progress);
            } else if (data.type === "metrics") {
              setMetrics({
                accuracy: data.accuracy,
                precision: data.precision,
                recall: data.recall,
                f1Score: data.f1_score,
                confusionMatrix: data.confusion_matrix,
                numSamples: data.num_samples,
                numFeatures: data.num_features,
              });
              addLog(`Training completed! Accuracy: ${(data.accuracy * 100).toFixed(1)}%`, "success");
            } else if (data.type === "error") {
              addLog(data.message, "error");
            }
          } catch {
            // Ignore partial JSON or invalid data
          }
        }
      }

    } catch (error) {
      console.error("Training error:", error);
      addLog("Backend error or disconnected. Please ensure ML server is running.", "error");
    } finally {
      setIsTraining(false);
    }
  };

  const getLogColor = (type: TrainingLog["type"]) => {
    switch (type) {
      case "success": return "text-emerald-400";
      case "error": return "text-rose-400";
      case "progress": return "text-sky-400";
      default: return "text-slate-400";
    }
  };

  const getLogIcon = (type: TrainingLog["type"]) => {
    switch (type) {
      case "success": return <CheckCircle className="w-3 h-3" />;
      case "error": return <XCircle className="w-3 h-3" />;
      case "progress": return <Loader2 className="w-3 h-3 animate-spin" />;
      default: return <Terminal className="w-3 h-3" />;
    }
  };

  return (
    <div className="glass-card rounded-3xl p-8 border border-white/10">
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-purple-500/20 flex items-center justify-center">
            <Brain className="w-5 h-5 text-purple-400" />
          </div>
            <div>
              <h3 className="text-xl font-bold text-white flex items-center gap-2">
                Train Model
                {modelStatus && (
                  <span className={`text-[10px] px-2 py-0.5 rounded-full border ${
                    modelStatus.trained 
                      ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-400" 
                      : "bg-amber-500/10 border-amber-500/20 text-amber-400"
                  }`}>
                    {modelStatus.trained ? "Trained" : "Not Trained"}
                  </span>
                )}
              </h3>
              <p className="text-sm text-slate-500">Retrain the ML classifier</p>
            </div>
        </div>
        
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-slate-500" />
            <select
              value={numSamples}
              onChange={(e) => setNumSamples(Number(e.target.value))}
              disabled={isTraining}
              className="bg-slate-800 border border-white/10 rounded-lg px-3 py-2 text-sm text-white focus:outline-none focus:border-purple-500"
            >
              <option value={50}>50 samples</option>
              <option value={100}>100 samples</option>
              <option value={200}>200 samples</option>
              <option value={500}>500 samples</option>
              <option value={1000}>1000 samples</option>
              <option value={0}>Entire Dataset</option>
            </select>
          </div>
          
          <button
            onClick={startTraining}
            disabled={isTraining}
            className="flex items-center gap-2 px-6 py-3 bg-purple-500 hover:bg-purple-600 disabled:bg-slate-700 text-white rounded-xl font-bold transition-all shadow-lg shadow-purple-500/20"
          >
            {isTraining ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            {isTraining ? "Training..." : "Train Model"}
          </button>
        </div>
      </div>

      {(isTraining || logs.length > 0) && (
        <div className="mb-6">
          <div className="flex items-center justify-between mb-2">
            <span className="text-sm text-slate-400">Training Progress</span>
            <span className="text-sm font-mono text-purple-400">{progress}%</span>
          </div>
          <div className="h-2 bg-slate-800 rounded-full overflow-hidden">
            <motion.div
              className="h-full bg-gradient-to-r from-purple-500 to-pink-500"
              initial={{ width: 0 }}
              animate={{ width: `${progress}%` }}
              transition={{ duration: 0.3 }}
            />
          </div>
        </div>
      )}

        <div className="relative min-h-[400px] flex flex-col justify-center">
          <AnimatePresence mode="wait">
            {logs.length > 0 && !metrics && (
              <motion.div
                key="logs"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="bg-slate-900/80 rounded-xl border border-white/5 p-4 h-80 overflow-y-auto font-mono text-xs scrollbar-thin scrollbar-thumb-white/10"
              >
                <div className="flex items-center gap-2 mb-3 pb-2 border-b border-white/5 sticky top-0 bg-slate-900/80 z-10">
                  <Terminal className="w-4 h-4 text-slate-500" />
                  <span className="text-slate-500 uppercase tracking-wider text-[10px] font-bold">Training Logs</span>
                </div>
                <div className="space-y-1">
                  {logs.map((log) => (
                    <div
                      key={log.id}
                      className={`flex items-start gap-2 py-0.5 ${getLogColor(log.type)}`}
                    >
                      <span className="mt-0.5 shrink-0">{getLogIcon(log.type)}</span>
                      <span className="text-slate-600 shrink-0 tabular-nums">
                        [{log.timestamp.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' })}]
                      </span>
                      <span className="break-all">{log.message}</span>
                    </div>
                  ))}
                  <div ref={logsEndRef} />
                </div>
              </motion.div>
            )}

            {metrics && (
              <motion.div
                key="metrics"
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.95 }}
                className="space-y-6 bg-purple-500/5 rounded-2xl p-6 border border-purple-500/10"
              >
            <div className="flex items-center gap-2 text-emerald-400">
              <CheckCircle className="w-5 h-5" />
              <span className="font-bold">Training Complete!</span>
            </div>
            
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              {[
                { label: "Accuracy", value: `${(metrics.accuracy * 100).toFixed(1)}%`, icon: BarChart3, color: "sky" },
                { label: "Precision", value: metrics.precision.toFixed(2), icon: Zap, color: "indigo" },
                { label: "Recall", value: metrics.recall.toFixed(2), icon: CheckCircle, color: "emerald" },
                { label: "F1-Score", value: metrics.f1Score.toFixed(2), icon: Brain, color: "amber" },
              ].map((m, i) => (
                <div key={i} className={`p-4 rounded-xl bg-${m.color}-500/10 border border-${m.color}-500/20 text-center`}>
                  <m.icon className={`w-5 h-5 mx-auto mb-2 text-${m.color}-400`} />
                  <div className={`text-2xl font-bold text-${m.color}-400`}>{m.value}</div>
                  <div className="text-[10px] text-slate-500 uppercase tracking-wider">{m.label}</div>
                </div>
              ))}
            </div>

            <div className="flex items-center gap-4 text-sm text-slate-500">
              <span>Samples: {metrics.numSamples}</span>
              <span>Features: {metrics.numFeatures}</span>
            </div>

            <div className="p-4 rounded-xl bg-slate-800/50 border border-white/5">
              <div className="text-xs text-slate-500 uppercase tracking-wider mb-3 text-center">Confusion Matrix</div>
              <div className="grid grid-cols-3 gap-2 text-center text-sm max-w-md mx-auto">
                <div />
                <div className="text-xs text-slate-500">Pred Normal</div>
                <div className="text-xs text-slate-500">Pred Abnormal</div>
                <div className="text-xs text-slate-500 text-right pr-2 self-center">Act Normal</div>
                <div className="bg-emerald-500/20 p-3 rounded-lg text-emerald-400 font-bold">{metrics.confusionMatrix[0][0]}</div>
                <div className="bg-slate-700/50 p-3 rounded-lg text-slate-400">{metrics.confusionMatrix[0][1]}</div>
                <div className="text-xs text-slate-500 text-right pr-2 self-center">Act Abnormal</div>
                <div className="bg-slate-700/50 p-3 rounded-lg text-slate-400">{metrics.confusionMatrix[1][0]}</div>
                <div className="bg-rose-500/20 p-3 rounded-lg text-rose-400 font-bold">{metrics.confusionMatrix[1][1]}</div>
              </div>
            </div>
            </motion.div>
          )}
        </AnimatePresence>

          {!isTraining && logs.length === 0 && !metrics && (
            <div className="flex-1 flex flex-col items-center justify-center text-center py-8 text-slate-500">
              <Brain className="w-12 h-12 mx-auto mb-4 opacity-30" />
              <p>Click "Train Model" to start training the classifier</p>
              <p className="text-xs mt-2 italic text-slate-600">Using entire dataset will take longer but provide better accuracy.</p>
            </div>
          )}
        </div>
      </div>
    );
}
