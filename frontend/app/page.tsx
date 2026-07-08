import { Navbar } from "../components/Navbar";
import { Hero } from "../components/Hero";
import { Pipeline } from "../components/Pipeline";
import { AnimationSection } from "../components/AnimationSection";
import { AnalysisView } from "../components/AnalysisView";

export default function Home() {
  return (
    <main className="min-h-screen bg-slate-950 text-white">
      <Navbar />
      <Hero />
      <Pipeline />
      <AnimationSection />
      <AnalysisView />
      
      {/* Footer */}
      <footer className="py-12 border-t border-white/5 bg-black">
        <div className="container mx-auto px-6 text-center text-slate-500 text-sm">
          <p>© 2026 PulseVision Research. Classification of Heart Sound Signals Using ML.</p>
        </div>
      </footer>
    </main>
  );
}
