"use client";

import { useRef, useState, useEffect, Suspense } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { MeshDistortMaterial, Float, Sphere } from "@react-three/drei";
import * as THREE from "three";

export type HeartStatus = "idle" | "processing" | "normal" | "abnormal";

interface HeartModelProps {
  status: HeartStatus;
}

function HeartModel({ status }: HeartModelProps) {
  const meshRef = useRef<THREE.Mesh>(null);

  const config = {
    idle: { color: "#0ea5e9", emissive: "#0369a1", distort: 0.4, speed: 2 },
    processing: { color: "#ffffff", emissive: "#ffffff", distort: 0.6, speed: 5 },
    normal: { color: "#10b981", emissive: "#059669", distort: 0.3, speed: 2 },
    abnormal: { color: "#f43f5e", emissive: "#e11d48", distort: 0.8, speed: 4 },
  };

  const current = config[status];

  useFrame((state) => {
    if (meshRef.current) {
      meshRef.current.rotation.y += 0.005;
      meshRef.current.position.y = Math.sin(state.clock.getElapsedTime()) * 0.1;
    }
  });

  return (
    <Float speed={current.speed} rotationIntensity={0.5} floatIntensity={1}>
      <Sphere ref={meshRef} args={[1.2, 64, 64]}>
        <MeshDistortMaterial
          color={current.color}
          speed={current.speed}
          distort={current.distort}
          radius={1}
          emissive={current.emissive}
          emissiveIntensity={status === "processing" ? 1.5 : 0.5}
          roughness={0.2}
          metalness={0.8}
        />
      </Sphere>
    </Float>
  );
}

export function ThreeHeart({ status = "idle" }: { status?: HeartStatus }) {
  const [mounted, setMounted] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setMounted(true);
  }, []);

  if (!mounted) {
    return <div className="w-full h-full min-h-[400px] bg-sky-500/5 rounded-full animate-pulse" />;
  }

  return (
    <div ref={containerRef} className="w-full h-full min-h-[400px] relative">
      <Suspense fallback={null}>
        <Canvas 
          camera={{ position: [0, 0, 5], fov: 45 }}
          dpr={[1, 2]}
          gl={{ antialias: true }}
          eventSource={containerRef as any}
          eventPrefix="client"
        >
          <ambientLight intensity={0.5} />
          <pointLight position={[10, 10, 10]} intensity={1.5} color="#fff" />
          <pointLight position={[-10, -10, -10]} intensity={0.5} color="#ec4899" />
          <HeartModel status={status} />
        </Canvas>
      </Suspense>
    </div>
  );
}
