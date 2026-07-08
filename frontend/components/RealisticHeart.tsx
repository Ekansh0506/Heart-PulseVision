"use client";

import { useRef, useMemo, Suspense, useEffect } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls, Environment, Float, Text, Html } from "@react-three/drei";
import * as THREE from "three";

interface HeartMeshProps {
  isBeating: boolean;
}

function createHeartShape() {
  const shape = new THREE.Shape();
  const x = 0, y = 0;
  
  shape.moveTo(x, y + 0.35);
  shape.bezierCurveTo(x, y + 0.35, x - 0.05, y, x - 0.35, y);
  shape.bezierCurveTo(x - 0.7, y, x - 0.7, y + 0.45, x - 0.7, y + 0.45);
  shape.bezierCurveTo(x - 0.7, y + 0.7, x - 0.45, y + 0.925, x, y + 1.15);
  shape.bezierCurveTo(x + 0.45, y + 0.925, x + 0.7, y + 0.7, x + 0.7, y + 0.45);
  shape.bezierCurveTo(x + 0.7, y + 0.45, x + 0.7, y, x + 0.35, y);
  shape.bezierCurveTo(x + 0.05, y, x, y + 0.35, x, y + 0.35);
  
  return shape;
}

function AnatomicalHeart({ isBeating }: HeartMeshProps) {
  const groupRef = useRef<THREE.Group>(null);
  const leftVentricleRef = useRef<THREE.Mesh>(null);
  const rightVentricleRef = useRef<THREE.Mesh>(null);
  const leftAtriumRef = useRef<THREE.Mesh>(null);
  const rightAtriumRef = useRef<THREE.Mesh>(null);
  const aortaRef = useRef<THREE.Mesh>(null);
  const pulmonaryArteryRef = useRef<THREE.Mesh>(null);
  const superiorVenaCavaRef = useRef<THREE.Mesh>(null);
  const inferiorVenaCavaRef = useRef<THREE.Mesh>(null);
  const pulmonaryVeinsRef = useRef<THREE.Group>(null);
  const coronaryArteriesRef = useRef<THREE.Group>(null);

  const myocardiumMaterial = useMemo(() => new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#8B1538"),
    roughness: 0.65,
    metalness: 0.05,
    clearcoat: 0.15,
    clearcoatRoughness: 0.4,
    emissive: new THREE.Color("#4A0D20"),
    emissiveIntensity: 0.08,
    side: THREE.DoubleSide,
  }), []);

  const endocardiumMaterial = useMemo(() => new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#C62B4E"),
    roughness: 0.3,
    metalness: 0.1,
    clearcoat: 0.4,
    clearcoatRoughness: 0.2,
    emissive: new THREE.Color("#6B1B30"),
    emissiveIntensity: 0.12,
  }), []);

  const arteryMaterial = useMemo(() => new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#B22234"),
    roughness: 0.45,
    metalness: 0.08,
    clearcoat: 0.25,
    clearcoatRoughness: 0.3,
    emissive: new THREE.Color("#5A1118"),
    emissiveIntensity: 0.1,
  }), []);

  const veinMaterial = useMemo(() => new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#1E3A5F"),
    roughness: 0.5,
    metalness: 0.05,
    clearcoat: 0.2,
    clearcoatRoughness: 0.4,
    emissive: new THREE.Color("#0F1D30"),
    emissiveIntensity: 0.08,
  }), []);

  const aortaMaterial = useMemo(() => new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#9E2A2B"),
    roughness: 0.4,
    metalness: 0.1,
    clearcoat: 0.3,
    clearcoatRoughness: 0.25,
    emissive: new THREE.Color("#4F1516"),
    emissiveIntensity: 0.12,
  }), []);

  const coronaryMaterial = useMemo(() => new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#DC143C"),
    roughness: 0.35,
    metalness: 0.15,
    clearcoat: 0.4,
    clearcoatRoughness: 0.2,
    emissive: new THREE.Color("#6E0A1E"),
    emissiveIntensity: 0.15,
  }), []);

  const fatMaterial = useMemo(() => new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#F0C674"),
    roughness: 0.7,
    metalness: 0,
    clearcoat: 0.1,
    transmission: 0.1,
    thickness: 0.5,
  }), []);

  const valveMaterial = useMemo(() => new THREE.MeshPhysicalMaterial({
    color: new THREE.Color("#FFE4E1"),
    roughness: 0.25,
    metalness: 0.05,
    clearcoat: 0.5,
    clearcoatRoughness: 0.15,
    transparent: true,
    opacity: 0.9,
  }), []);

  const leftVentricleGeometry = useMemo(() => {
    const geometry = new THREE.SphereGeometry(0.55, 64, 64);
    const positions = geometry.attributes.position;
    const vertex = new THREE.Vector3();
    
    for (let i = 0; i < positions.count; i++) {
      vertex.fromBufferAttribute(positions, i);
      const theta = Math.atan2(vertex.z, vertex.x);
      const phi = Math.acos(vertex.y / 0.55);
      vertex.y *= 1.4;
      if (vertex.y < 0) {
        const taper = 1 - Math.pow(Math.abs(vertex.y) / 0.77, 1.5) * 0.6;
        vertex.x *= taper;
        vertex.z *= taper;
      }
      vertex.x *= 0.95;
      positions.setXYZ(i, vertex.x, vertex.y, vertex.z);
    }
    geometry.computeVertexNormals();
    return geometry;
  }, []);

  const rightVentricleGeometry = useMemo(() => {
    const geometry = new THREE.SphereGeometry(0.45, 64, 64);
    const positions = geometry.attributes.position;
    const vertex = new THREE.Vector3();
    
    for (let i = 0; i < positions.count; i++) {
      vertex.fromBufferAttribute(positions, i);
      vertex.y *= 1.2;
      if (vertex.x > 0) {
        vertex.x *= 0.7;
      }
      if (vertex.y < 0) {
        const taper = 1 - Math.pow(Math.abs(vertex.y) / 0.54, 1.3) * 0.5;
        vertex.x *= taper;
        vertex.z *= taper;
      }
      positions.setXYZ(i, vertex.x, vertex.y, vertex.z);
    }
    geometry.computeVertexNormals();
    return geometry;
  }, []);

  const leftAtriumGeometry = useMemo(() => {
    const geometry = new THREE.SphereGeometry(0.38, 48, 48);
    const positions = geometry.attributes.position;
    const vertex = new THREE.Vector3();
    
    for (let i = 0; i < positions.count; i++) {
      vertex.fromBufferAttribute(positions, i);
      vertex.y *= 0.85;
      vertex.x *= 1.1;
      if (vertex.y < 0) {
        vertex.y *= 0.7;
      }
      positions.setXYZ(i, vertex.x, vertex.y, vertex.z);
    }
    geometry.computeVertexNormals();
    return geometry;
  }, []);

  const rightAtriumGeometry = useMemo(() => {
    const geometry = new THREE.SphereGeometry(0.35, 48, 48);
    const positions = geometry.attributes.position;
    const vertex = new THREE.Vector3();
    
    for (let i = 0; i < positions.count; i++) {
      vertex.fromBufferAttribute(positions, i);
      vertex.y *= 0.8;
      if (vertex.x < 0) {
        vertex.x *= 0.85;
      }
      positions.setXYZ(i, vertex.x, vertex.y, vertex.z);
    }
    geometry.computeVertexNormals();
    return geometry;
  }, []);

  const createVesselCurve = (points: THREE.Vector3[]) => {
    return new THREE.CatmullRomCurve3(points);
  };

  const aortaCurve = useMemo(() => createVesselCurve([
    new THREE.Vector3(-0.15, 0.45, 0),
    new THREE.Vector3(-0.2, 0.7, 0.05),
    new THREE.Vector3(-0.15, 0.95, 0.08),
    new THREE.Vector3(0.1, 1.15, 0.05),
    new THREE.Vector3(0.35, 1.1, -0.05),
    new THREE.Vector3(0.45, 0.9, -0.15),
  ]), []);

  const pulmonaryArteryCurve = useMemo(() => createVesselCurve([
    new THREE.Vector3(0.15, 0.35, 0.15),
    new THREE.Vector3(0.08, 0.55, 0.22),
    new THREE.Vector3(-0.1, 0.7, 0.2),
    new THREE.Vector3(-0.25, 0.75, 0.15),
  ]), []);

  const superiorVenaCavaCurve = useMemo(() => createVesselCurve([
    new THREE.Vector3(0.35, 0.35, 0.05),
    new THREE.Vector3(0.4, 0.55, 0),
    new THREE.Vector3(0.38, 0.8, -0.05),
    new THREE.Vector3(0.35, 1.0, -0.08),
  ]), []);

  const inferiorVenaCavaCurve = useMemo(() => createVesselCurve([
    new THREE.Vector3(0.32, 0.15, 0),
    new THREE.Vector3(0.35, -0.1, 0.05),
    new THREE.Vector3(0.38, -0.35, 0.08),
  ]), []);

  useFrame((state) => {
    if (!groupRef.current) return;
    
    const time = state.clock.getElapsedTime();
    
    if (isBeating) {
      const heartCycle = time * 1.2;
      const systole = Math.pow(Math.max(0, Math.sin(heartCycle * Math.PI)), 2);
      const diastole = Math.pow(Math.max(0, -Math.sin(heartCycle * Math.PI)), 1.5);
      
      if (leftVentricleRef.current) {
        const lvContract = 1 - systole * 0.12;
        leftVentricleRef.current.scale.set(lvContract, 1 + systole * 0.05, lvContract);
      }
      
      if (rightVentricleRef.current) {
        const rvContract = 1 - systole * 0.1;
        rightVentricleRef.current.scale.set(rvContract, 1 + systole * 0.04, rvContract);
      }
      
      if (leftAtriumRef.current) {
        const laExpand = 1 + diastole * 0.08;
        leftAtriumRef.current.scale.set(laExpand, laExpand * 0.95, laExpand);
      }
      
      if (rightAtriumRef.current) {
        const raExpand = 1 + diastole * 0.07;
        rightAtriumRef.current.scale.set(raExpand, raExpand * 0.95, raExpand);
      }
      
      if (aortaRef.current) {
        aortaRef.current.scale.y = 1 + systole * 0.03;
      }
      
      if (pulmonaryArteryRef.current) {
        pulmonaryArteryRef.current.scale.y = 1 + systole * 0.025;
      }
      
      const pulseScale = 1 + systole * 0.02;
      groupRef.current.scale.setScalar(pulseScale);
    }
    
    groupRef.current.rotation.y = Math.sin(time * 0.2) * 0.1;
  });

  return (
    <group ref={groupRef} position={[0, -0.2, 0]}>
      <mesh 
        ref={leftVentricleRef} 
        geometry={leftVentricleGeometry}
        material={myocardiumMaterial}
        position={[-0.2, -0.25, 0]}
      />
      
      <mesh 
        ref={rightVentricleRef} 
        geometry={rightVentricleGeometry}
        material={myocardiumMaterial}
        position={[0.25, -0.15, 0.15]}
      />
      
      <mesh 
        ref={leftAtriumRef} 
        geometry={leftAtriumGeometry}
        material={endocardiumMaterial}
        position={[-0.25, 0.45, -0.08]}
      />
      
      <mesh 
        ref={rightAtriumRef} 
        geometry={rightAtriumGeometry}
        material={endocardiumMaterial}
        position={[0.3, 0.4, 0.08]}
      />
      
      <group position={[-0.15, 0.2, 0]}>
        <mesh material={myocardiumMaterial}>
          <sphereGeometry args={[0.18, 32, 32, 0, Math.PI * 2, 0, Math.PI / 2]} />
        </mesh>
      </group>
      
      <group position={[0.2, 0.18, 0.12]}>
        <mesh material={myocardiumMaterial}>
          <sphereGeometry args={[0.15, 32, 32, 0, Math.PI * 2, 0, Math.PI / 2]} />
        </mesh>
      </group>
      
      <mesh ref={aortaRef}>
        <tubeGeometry args={[aortaCurve, 64, 0.12, 32, false]} />
        <primitive object={aortaMaterial} attach="material" />
      </mesh>
      
      <mesh position={[-0.2, 0.65, 0.02]} rotation={[0, 0, 0.3]}>
        <torusGeometry args={[0.14, 0.03, 16, 32]} />
        <primitive object={aortaMaterial} attach="material" />
      </mesh>
      
      <mesh ref={pulmonaryArteryRef}>
        <tubeGeometry args={[pulmonaryArteryCurve, 48, 0.09, 24, false]} />
        <primitive object={arteryMaterial} attach="material" />
      </mesh>
      
      <mesh position={[-0.18, 0.72, 0.18]} rotation={[0.2, -0.5, 0]}>
        <cylinderGeometry args={[0.05, 0.07, 0.2, 16]} />
        <primitive object={arteryMaterial} attach="material" />
      </mesh>
      <mesh position={[-0.32, 0.7, 0.12]} rotation={[0.1, 0.3, -0.4]}>
        <cylinderGeometry args={[0.04, 0.06, 0.18, 16]} />
        <primitive object={arteryMaterial} attach="material" />
      </mesh>
      
      <mesh ref={superiorVenaCavaRef}>
        <tubeGeometry args={[superiorVenaCavaCurve, 48, 0.08, 24, false]} />
        <primitive object={veinMaterial} attach="material" />
      </mesh>
      
      <mesh ref={inferiorVenaCavaRef}>
        <tubeGeometry args={[inferiorVenaCavaCurve, 48, 0.08, 24, false]} />
        <primitive object={veinMaterial} attach="material" />
      </mesh>
      
      <group ref={pulmonaryVeinsRef}>
        <mesh position={[-0.42, 0.5, -0.12]} rotation={[0, 0.4, 0.3]}>
          <cylinderGeometry args={[0.04, 0.05, 0.25, 16]} />
          <primitive object={arteryMaterial} attach="material" />
        </mesh>
        <mesh position={[-0.38, 0.55, -0.2]} rotation={[0.2, 0.6, 0.4]}>
          <cylinderGeometry args={[0.035, 0.045, 0.22, 16]} />
          <primitive object={arteryMaterial} attach="material" />
        </mesh>
        <mesh position={[-0.35, 0.4, -0.15]} rotation={[-0.1, 0.3, 0.2]}>
          <cylinderGeometry args={[0.035, 0.045, 0.2, 16]} />
          <primitive object={arteryMaterial} attach="material" />
        </mesh>
        <mesh position={[-0.4, 0.35, -0.18]} rotation={[-0.2, 0.5, 0.1]}>
          <cylinderGeometry args={[0.03, 0.04, 0.18, 16]} />
          <primitive object={arteryMaterial} attach="material" />
        </mesh>
      </group>
      
      <group ref={coronaryArteriesRef}>
        {/* Left Anterior Descending (LAD) */}
        <mesh position={[-0.1, 0.15, 0.35]} rotation={[1.2, 0, 0.2]}>
          <tubeGeometry args={[
            new THREE.CatmullRomCurve3([
              new THREE.Vector3(0, 0, 0),
              new THREE.Vector3(-0.05, -0.15, 0.02),
              new THREE.Vector3(-0.08, -0.35, 0.05),
              new THREE.Vector3(-0.05, -0.55, 0.03),
            ]), 32, 0.015, 12, false
          ]} />
          <primitive object={coronaryMaterial} attach="material" />
        </mesh>
        
        {/* Left Circumflex */}
        <mesh position={[-0.3, 0.2, 0.2]} rotation={[0.5, -0.3, 0.8]}>
          <tubeGeometry args={[
            new THREE.CatmullRomCurve3([
              new THREE.Vector3(0, 0, 0),
              new THREE.Vector3(-0.12, -0.05, 0.08),
              new THREE.Vector3(-0.2, -0.15, 0.12),
              new THREE.Vector3(-0.25, -0.3, 0.08),
            ]), 32, 0.012, 12, false
          ]} />
          <primitive object={coronaryMaterial} attach="material" />
        </mesh>
        
        {/* Right Coronary Artery */}
        <mesh position={[0.25, 0.25, 0.25]} rotation={[0.8, 0.5, -0.2]}>
          <tubeGeometry args={[
            new THREE.CatmullRomCurve3([
              new THREE.Vector3(0, 0, 0),
              new THREE.Vector3(0.1, -0.08, 0.05),
              new THREE.Vector3(0.15, -0.2, 0.1),
              new THREE.Vector3(0.12, -0.35, 0.08),
              new THREE.Vector3(0.05, -0.45, 0.05),
            ]), 32, 0.013, 12, false
          ]} />
          <primitive object={coronaryMaterial} attach="material" />
        </mesh>
      </group>
      
      {/* Epicardial fat deposits */}
      <mesh position={[0.05, 0.35, 0.25]} material={fatMaterial}>
        <sphereGeometry args={[0.06, 16, 16]} />
      </mesh>
      <mesh position={[-0.08, 0.38, 0.22]} material={fatMaterial}>
        <sphereGeometry args={[0.05, 16, 16]} />
      </mesh>
      <mesh position={[0.15, 0.3, 0.28]} material={fatMaterial}>
        <sphereGeometry args={[0.045, 16, 16]} />
      </mesh>
      
      {/* Left Auricle (ear-like appendage) */}
      <mesh position={[-0.4, 0.55, 0.1]} rotation={[0.2, 0.5, 0.3]} material={endocardiumMaterial}>
        <coneGeometry args={[0.08, 0.15, 16]} />
      </mesh>
      
      {/* Right Auricle */}
      <mesh position={[0.42, 0.48, 0.15]} rotation={[0.1, -0.4, -0.2]} material={endocardiumMaterial}>
        <coneGeometry args={[0.07, 0.12, 16]} />
      </mesh>
      
      {/* Aortic valve region */}
      <mesh position={[-0.15, 0.42, 0.02]} rotation={[0.2, 0, 0]} material={valveMaterial}>
        <torusGeometry args={[0.08, 0.02, 8, 24]} />
      </mesh>
      
      {/* Pulmonary valve region */}
      <mesh position={[0.1, 0.38, 0.18]} rotation={[0.3, 0.2, 0]} material={valveMaterial}>
        <torusGeometry args={[0.06, 0.015, 8, 24]} />
      </mesh>
      
      {/* Interventricular septum indicator */}
      <mesh position={[0.02, -0.1, 0.08]} rotation={[0, -0.2, 0]}>
        <boxGeometry args={[0.03, 0.5, 0.02]} />
        <meshPhysicalMaterial 
          color="#6B1B30" 
          roughness={0.6} 
          metalness={0.05}
          transparent
          opacity={0.3}
        />
      </mesh>
      
      {/* Apex of the heart */}
      <mesh position={[-0.05, -0.75, 0.05]} rotation={[0.1, 0, 0.15]} material={myocardiumMaterial}>
        <coneGeometry args={[0.25, 0.35, 32]} />
      </mesh>
    </group>
  );
}

function BloodParticles() {
  const particlesRef = useRef<THREE.Points>(null);
  const count = 300;
  
  const { positions, colors } = useMemo(() => {
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);
    const oxygenatedColor = new THREE.Color("#DC143C");
    const deoxygenatedColor = new THREE.Color("#4A0D20");
    
    for (let i = 0; i < count; i++) {
      const angle = Math.random() * Math.PI * 2;
      const radius = 1.8 + Math.random() * 1.2;
      pos[i * 3] = Math.cos(angle) * radius;
      pos[i * 3 + 1] = (Math.random() - 0.5) * 3;
      pos[i * 3 + 2] = Math.sin(angle) * radius;
      
      const isOxygenated = Math.random() > 0.4;
      const color = isOxygenated ? oxygenatedColor : deoxygenatedColor;
      col[i * 3] = color.r;
      col[i * 3 + 1] = color.g;
      col[i * 3 + 2] = color.b;
    }
    return { positions: pos, colors: col };
  }, []);

  useFrame((state) => {
    if (!particlesRef.current) return;
    particlesRef.current.rotation.y = state.clock.getElapsedTime() * 0.08;
    
    const posArray = particlesRef.current.geometry.attributes.position.array as Float32Array;
    for (let i = 0; i < count; i++) {
      const i3 = i * 3;
      posArray[i3 + 1] += Math.sin(state.clock.getElapsedTime() * 1.5 + i * 0.5) * 0.001;
    }
    particlesRef.current.geometry.attributes.position.needsUpdate = true;
  });

  return (
    <points ref={particlesRef}>
      <bufferGeometry>
        <bufferAttribute
          attach="attributes-position"
          count={count}
          array={positions}
          itemSize={3}
        />
        <bufferAttribute
          attach="attributes-color"
          count={count}
          array={colors}
          itemSize={3}
        />
      </bufferGeometry>
      <pointsMaterial
        size={0.025}
        vertexColors
        transparent
        opacity={0.7}
        sizeAttenuation
      />
    </points>
  );
}

function Lighting() {
  return (
    <>
      <ambientLight intensity={0.25} />
      <directionalLight 
        position={[5, 8, 5]} 
        intensity={1.2} 
        color="#fff5f5" 
        castShadow
      />
      <directionalLight 
        position={[-5, -3, -5]} 
        intensity={0.4} 
        color="#fecaca" 
      />
      <pointLight 
        position={[0, 2, 3]} 
        intensity={0.8} 
        color="#fca5a5" 
        distance={10}
      />
      <pointLight 
        position={[-2, 0, 2]} 
        intensity={0.5} 
        color="#ef4444" 
        distance={8}
      />
      <spotLight
        position={[0, 5, 2]}
        angle={0.4}
        penumbra={1}
        intensity={0.6}
        color="#fee2e2"
        castShadow
      />
      <hemisphereLight
        color="#fee2e2"
        groundColor="#1e1e1e"
        intensity={0.3}
      />
    </>
  );
}

interface RealisticHeartProps {
  isBeating?: boolean;
  showControls?: boolean;
}

export function RealisticHeart({ isBeating = true, showControls = true }: RealisticHeartProps) {
  return (
    <div className="w-full h-full min-h-[500px] relative">
      <Suspense fallback={
        <div className="w-full h-full flex items-center justify-center">
          <div className="w-24 h-24 rounded-full border-4 border-red-500/30 border-t-red-500 animate-spin" />
        </div>
      }>
        <Canvas
          camera={{ position: [0, 0, 3.5], fov: 45 }}
          dpr={[1, 2]}
          gl={{ antialias: true, alpha: true }}
          shadows
        >
          <color attach="background" args={["#080808"]} />
          <fog attach="fog" args={["#080808", 4, 12]} />
          
          <Lighting />
          
          <Float speed={1} rotationIntensity={0.15} floatIntensity={0.3}>
            <AnatomicalHeart isBeating={isBeating} />
          </Float>
          
          <BloodParticles />
          
          {showControls && (
            <OrbitControls
              enableZoom={true}
              enablePan={false}
              minDistance={2}
              maxDistance={6}
              autoRotate
              autoRotateSpeed={0.3}
              maxPolarAngle={Math.PI * 0.85}
              minPolarAngle={Math.PI * 0.15}
            />
          )}
          
          <Environment preset="city" />
        </Canvas>
      </Suspense>
    </div>
  );
}
