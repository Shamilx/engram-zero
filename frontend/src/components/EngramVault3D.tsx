"use client";

import { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import { RotateCcw } from "lucide-react";
import * as THREE from "three";

export type Vault3DMode = "recall" | "isolate" | "erase";

const MODES: {
  id: Vault3DMode;
  label: string;
  headline: string;
  caption: string;
  metricLabel: string;
  metricValue: string;
}[] = [
  {
    id: "recall",
    label: "Write Fact",
    headline: "Inject entity state without retraining",
    caption:
      "Write structured facts into a CPU RAM hash table while base weights stay frozen and prompt length stays constant.",
    metricLabel: "Backbone state",
    metricValue: "Frozen",
  },
  {
    id: "isolate",
    label: "Isolate Vaults",
    headline: "Role-scoped vaults mounted pre-inference",
    caption:
      "Public and restricted facts live in separate RAM tables. Unauthorized sessions never mount restricted vaults during the forward pass.",
    metricLabel: "Unauthorized access",
    metricValue: "Blocked",
  },
  {
    id: "erase",
    label: "Physical Delete",
    headline: "Zero a stored slice on demand",
    caption:
      "Overwrite the exact hash-table slices to zero with no model retraining, no stale bleed, and a SHA-256 erasure receipt.",
    metricLabel: "Memory state",
    metricValue: "Zeroed",
  },
];

export function EngramVault3D() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const modeRef = useRef<Vault3DMode>("recall");
  const resetCamRef = useRef<(() => void) | null>(null);
  const shockRef = useRef<number>(0);

  const [mode, setMode] = useState<Vault3DMode>("recall");
  const [autoCycle, setAutoCycle] = useState<boolean>(true);
  const [webglReady, setWebglReady] = useState<boolean>(true);

  useEffect(() => {
    modeRef.current = mode;
    if (mode === "erase") {
      shockRef.current = 0.01;
    }
  }, [mode]);

  useEffect(() => {
    if (!autoCycle) return;
    const order: Vault3DMode[] = ["recall", "isolate", "erase"];
    const timer = setInterval(() => {
      setMode((prev) => order[(order.indexOf(prev) + 1) % order.length]);
    }, 5200);
    return () => clearInterval(timer);
  }, [autoCycle]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
      });
    } catch {
      setWebglReady(false);
      return;
    }

    const width = container.clientWidth || 1120;
    const height = container.clientHeight || 520;

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.setClearColor(0x0b0c0f, 1);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x0b0c0f, 0.042);

    const camera = new THREE.PerspectiveCamera(35, width / height, 0.1, 100);
    camera.position.set(0, 1.8, 10.6);
    camera.lookAt(0, 0, 0);

    // 3-Point Studio Lighting (Real sculpted depth, metallic sheen, subtle Emerald key accent)
    const ambient = new THREE.AmbientLight(0xffffff, 0.55);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.85);
    keyLight.position.set(6, 9, 7);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xd4d8e2, 1.1);
    rimLight.position.set(-7, 4, -6);
    scene.add(rimLight);

    const signalLight = new THREE.PointLight(0x10b981, 3.0, 11);
    signalLight.position.set(1.5, -0.4, 2.2);
    scene.add(signalLight);

    const root = new THREE.Group();
    scene.add(root);

    // Subtle circular architectural pedestal ring underneath
    const floorRingGeo = new THREE.RingGeometry(4.6, 4.64, 96);
    const floorRingMat = new THREE.MeshBasicMaterial({
      color: 0x262830,
      side: THREE.DoubleSide,
    });
    const floorRing = new THREE.Mesh(floorRingGeo, floorRingMat);
    floorRing.rotation.x = -Math.PI / 2;
    floorRing.position.y = -2.55;
    root.add(floorRing);

    const innerFloorRingGeo = new THREE.RingGeometry(2.3, 2.33, 96);
    const innerFloorRing = new THREE.Mesh(innerFloorRingGeo, floorRingMat);
    innerFloorRing.rotation.x = -Math.PI / 2;
    innerFloorRing.position.y = -2.55;
    root.add(innerFloorRing);

    // 1. CENTER MONOLITH: 18 Sculpted Ceramic-Obsidian Circular Discs (Zero boxy square vibe!)
    const monolith = new THREE.Group();
    root.add(monolith);

    const discGeo = new THREE.CylinderGeometry(1.58, 1.58, 0.075, 64);
    const discMatFrozen = new THREE.MeshStandardMaterial({
      color: 0x1d2028,
      metalness: 0.45,
      roughness: 0.32,
    });
    const discMatHook = new THREE.MeshStandardMaterial({
      color: 0x10b981,
      emissive: 0x10b981,
      emissiveIntensity: 0.45,
      metalness: 0.25,
      roughness: 0.22,
    });

    const activeIdx = 6;
    const hookY = (activeIdx - 8.5) * 0.24;

    for (let i = 0; i < 18; i++) {
      const y = (i - 8.5) * 0.24;
      const isHook = i === activeIdx;
      const mesh = new THREE.Mesh(discGeo, isHook ? discMatHook : discMatFrozen);
      mesh.position.y = y;
      if (isHook) mesh.scale.set(1.06, 1.25, 1.06);
      monolith.add(mesh);
    }

    // Precision glowing torus ring climbing upward through the frozen layers during Recall
    const climbRingGeo = new THREE.TorusGeometry(1.74, 0.022, 16, 80);
    const climbRingMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.85,
    });
    const climbRing = new THREE.Mesh(climbRingGeo, climbRingMat);
    climbRing.rotation.x = Math.PI / 2;
    monolith.add(climbRing);

    // 2. LEFT ORBITAL ARC: Public Operations Vault (12 smooth machined capsules)
    const publicVault = new THREE.Group();
    publicVault.position.set(-4.1, 0.05, 0.2);
    root.add(publicVault);

    const capsuleGeo = new THREE.SphereGeometry(0.18, 24, 24);
    const publicOrbMat = new THREE.MeshStandardMaterial({
      color: 0xe5e7eb,
      metalness: 0.2,
      roughness: 0.25,
    });
    const shellGeo = new THREE.TorusGeometry(1.05, 0.014, 12, 64);
    const shellMat = new THREE.MeshBasicMaterial({
      color: 0x3b3f4c,
      transparent: true,
      opacity: 0.75,
    });
    const publicRing = new THREE.Mesh(shellGeo, shellMat);
    publicVault.add(publicRing);

    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      const orb = new THREE.Mesh(capsuleGeo, publicOrbMat);
      orb.position.set(Math.cos(a) * 0.72, Math.sin(a) * 0.72, Math.sin(a * 2) * 0.28);
      publicVault.add(orb);
    }

    // 3. RIGHT ORBITAL CLUSTER: Executive Vault (Interactive machined ceramic & Emerald spheres)
    const execVault = new THREE.Group();
    execVault.position.set(4.1, 0.05, 0.2);
    root.add(execVault);

    const execRing = new THREE.Mesh(shellGeo, shellMat.clone());
    execVault.add(execRing);

    // Protective isolation sphere (fades in during Isolate mode)
    const shieldGeo = new THREE.IcosahedronGeometry(1.25, 2);
    const shieldMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      wireframe: true,
      transparent: true,
      opacity: 0,
    });
    const shieldCage = new THREE.Mesh(shieldGeo, shieldMat);
    execVault.add(shieldCage);

    interface VaultNode {
      mesh: THREE.Mesh;
      basePos: THREE.Vector3;
      scatterDir: THREE.Vector3;
      isActive: boolean;
    }
    const execNodes: VaultNode[] = [];

    for (let i = 0; i < 12; i++) {
      const phi = Math.acos(1 - (2 * (i + 0.5)) / 12);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      const r = 0.78;
      const basePos = new THREE.Vector3(
        r * Math.sin(phi) * Math.cos(theta),
        r * Math.cos(phi),
        r * Math.sin(phi) * Math.sin(theta)
      );
      const isActive = i % 3 === 0;
      const mat = new THREE.MeshStandardMaterial({
        color: isActive ? 0x10b981 : 0xf4f4f2,
        emissive: isActive ? 0x10b981 : 0x000000,
        emissiveIntensity: isActive ? 0.42 : 0,
        metalness: 0.25,
        roughness: 0.2,
        transparent: true,
        opacity: 1,
      });
      const mesh = new THREE.Mesh(capsuleGeo, mat);
      mesh.position.copy(basePos);
      execVault.add(mesh);
      execNodes.push({
        mesh,
        basePos,
        scatterDir: basePos.clone().normalize().multiplyScalar(2.1),
        isActive,
      });
    }

    // Expanding shockwave ring on 0.086 ms physical erase
    const shockGeo = new THREE.RingGeometry(0.5, 0.57, 64);
    const shockMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0,
    });
    const shockRing = new THREE.Mesh(shockGeo, shockMat);
    shockRing.rotation.x = Math.PI / 2;
    execVault.add(shockRing);

    // 4. REAL 3D FIBER-OPTIC TUBE CONDUITS (TubeGeometry, not flat lines!)
    const rightCurve = new THREE.QuadraticBezierCurve3(
      new THREE.Vector3(3.35, 0.05, 0.2),
      new THREE.Vector3(2.35, hookY + 1.15, 0.75),
      new THREE.Vector3(1.62, hookY, 0)
    );
    const rightTubeGeo = new THREE.TubeGeometry(rightCurve, 48, 0.018, 12, false);
    const rightTubeMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.8,
    });
    const rightTube = new THREE.Mesh(rightTubeGeo, rightTubeMat);
    root.add(rightTube);

    const leftCurve = new THREE.QuadraticBezierCurve3(
      new THREE.Vector3(-3.35, 0.05, 0.2),
      new THREE.Vector3(-2.35, hookY + 0.9, 0.5),
      new THREE.Vector3(-1.62, hookY, 0)
    );
    const leftTubeGeo = new THREE.TubeGeometry(leftCurve, 40, 0.012, 10, false);
    const leftTubeMat = new THREE.MeshBasicMaterial({
      color: 0x6b7280,
      transparent: true,
      opacity: 0.45,
    });
    const leftTube = new THREE.Mesh(leftTubeGeo, leftTubeMat);
    root.add(leftTube);

    // Traveling luminous pulses along right conduit
    const pulseGeo = new THREE.SphereGeometry(0.075, 16, 16);
    const pulseMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    const pulses = [0, 1, 2, 3].map(() => {
      const m = new THREE.Mesh(pulseGeo, pulseMat);
      root.add(m);
      return m;
    });

    // Drag-to-orbit + smooth hover parallax + cinematic mode camera target
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    let orbitY = 0;
    let orbitX = 0;
    let hoverY = 0;
    let hoverX = 0;

    resetCamRef.current = () => {
      orbitY = 0;
      orbitX = 0;
    };

    const onPointerDown = (e: PointerEvent) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    };
    const onPointerUp = () => {
      dragging = false;
    };
    const onPointerMove = (e: PointerEvent) => {
      const rect = container.getBoundingClientRect();
      if (dragging) {
        orbitY += (e.clientX - lastX) * 0.0075;
        orbitX = Math.max(-0.5, Math.min(0.5, orbitX + (e.clientY - lastY) * 0.005));
        lastX = e.clientX;
        lastY = e.clientY;
      } else {
        const nx = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
        const ny = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
        hoverY = nx * 0.18;
        hoverX = ny * 0.09;
      }
    };

    container.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointerup", onPointerUp);
    container.addEventListener("pointermove", onPointerMove);

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 1120;
      const h = container.clientHeight || 520;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", handleResize);

    let animId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      const curMode = modeRef.current;

      // Cinematic camera shift per mode
      const desiredCamX = curMode === "isolate" ? 0.9 : curMode === "erase" ? 1.2 : 0;
      const desiredCamY = curMode === "erase" ? 2.15 : 1.8;
      camera.position.x += (desiredCamX - camera.position.x) * 0.045;
      camera.position.y += (desiredCamY - camera.position.y) * 0.045;
      camera.lookAt(0, -0.05, 0);

      root.rotation.y += (orbitY + hoverY - root.rotation.y) * 0.065;
      root.rotation.x += (orbitX + hoverX - root.rotation.x) * 0.065;

      publicVault.rotation.y = t * 0.35;
      publicVault.rotation.z = Math.sin(t * 0.25) * 0.15;

      const targetExecX = curMode === "isolate" ? 5.25 : 4.1;
      execVault.position.x += (targetExecX - execVault.position.x) * 0.08;
      execVault.rotation.y = curMode === "isolate" ? 0.3 : -t * 0.4;
      execVault.rotation.x = Math.cos(t * 0.22) * 0.15;

      shieldMat.opacity += ((curMode === "isolate" ? 0.35 : 0) - shieldMat.opacity) * 0.1;
      rightTubeMat.opacity += ((curMode === "recall" ? 0.85 : 0.06) - rightTubeMat.opacity) * 0.1;
      signalLight.intensity +=
        ((curMode === "recall" ? 3.2 : curMode === "erase" ? 4.4 : 0.6) -
          signalLight.intensity) *
        0.08;

      if (curMode === "recall") {
        const climb = (t * 0.5) % 1;
        climbRing.visible = true;
        climbRing.position.y = hookY + climb * (2.25 - hookY);
        climbRingMat.opacity = Math.sin(climb * Math.PI) * 0.9;
      } else {
        climbRing.visible = false;
      }

      if (shockRef.current > 0) {
        shockRef.current += 0.032;
        const p = shockRef.current;
        if (p >= 1) {
          shockRef.current = 0;
          shockMat.opacity = 0;
        } else {
          const sc = 1 + p * 4.8;
          shockRing.scale.set(sc, sc, 1);
          shockMat.opacity = (1 - p) * 0.85;
        }
      }

      for (const n of execNodes) {
        const mat = n.mesh.material as THREE.MeshStandardMaterial;
        if (curMode === "erase" && n.isActive) {
          const tp = n.basePos.clone().add(n.scatterDir);
          n.mesh.position.lerp(tp, 0.09);
          n.mesh.scale.lerp(new THREE.Vector3(0.01, 0.01, 0.01), 0.12);
          mat.opacity += (0.04 - mat.opacity) * 0.12;
        } else {
          n.mesh.position.lerp(n.basePos, 0.1);
          const sc = curMode === "recall" && n.isActive ? 1.22 : 1.0;
          n.mesh.scale.lerp(new THREE.Vector3(sc, sc, sc), 0.1);
          const op = curMode === "isolate" ? 0.35 : 1;
          mat.opacity += (op - mat.opacity) * 0.1;
        }
      }

      pulses.forEach((p, idx) => {
        if (curMode === "recall") {
          p.visible = true;
          const u = (t * 0.52 + idx / pulses.length) % 1;
          rightCurve.getPoint(u, p.position);
        } else {
          p.visible = false;
        }
      });

      renderer.render(scene, camera);
    };

    animate();

    return () => {
      cancelAnimationFrame(animId);
      container.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointerup", onPointerUp);
      container.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("resize", handleResize);
      floorRingGeo.dispose();
      innerFloorRingGeo.dispose();
      floorRingMat.dispose();
      discGeo.dispose();
      discMatFrozen.dispose();
      discMatHook.dispose();
      climbRingGeo.dispose();
      climbRingMat.dispose();
      capsuleGeo.dispose();
      publicOrbMat.dispose();
      shellGeo.dispose();
      shellMat.dispose();
      shieldGeo.dispose();
      shieldMat.dispose();
      shockGeo.dispose();
      shockMat.dispose();
      rightTubeGeo.dispose();
      rightTubeMat.dispose();
      leftTubeGeo.dispose();
      leftTubeMat.dispose();
      pulseGeo.dispose();
      pulseMat.dispose();
      renderer.dispose();
    };
  }, []);

  const activeInfo = MODES.find((m) => m.id === mode) ?? MODES[0];

  return (
    <div className="overflow-hidden rounded-[28px] border border-ink/10 bg-[#0B0C0F] text-paper shadow-[0_32px_90px_-24px_rgba(12,13,16,0.34)]">
      {/* Floating Rounded Top HUD */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-paper/10 px-5 py-4 sm:px-7">
        <div
          role="tablist"
          aria-label="3D Vault modes"
          className="inline-flex flex-wrap items-center gap-1 rounded-full bg-paper/8 p-1"
        >
          {MODES.map((m) => {
            const active = mode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => {
                  setMode(m.id);
                  setAutoCycle(false);
                }}
                className={`relative h-8 whitespace-nowrap rounded-full px-4 text-xs font-medium transition-colors duration-150 ${
                  active ? "text-ink" : "text-paper/75 hover:text-paper"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="sculpture-mode-pill"
                    transition={{ type: "spring", stiffness: 420, damping: 32 }}
                    className="absolute inset-0 rounded-full bg-paper"
                  />
                )}
                <span className="relative z-10">{m.label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-4 text-xs text-paper/60">
          <span className="hidden md:inline">Drag to orbit sculpture</span>
          <button
            type="button"
            onClick={() => resetCamRef.current?.()}
            className="inline-flex items-center gap-1.5 rounded-full border border-paper/15 px-3 py-1 text-xs text-paper/80 transition-colors hover:border-paper/35 hover:text-paper"
          >
            <RotateCcw className="h-3 w-3" aria-hidden="true" />
            <span>Reset</span>
          </button>
        </div>
      </div>

      {/* Sculpted 3D WebGL Canvas */}
      <div className="relative h-[300px] w-full overflow-hidden sm:h-[340px] lg:h-[360px]">
        {webglReady ? (
          <div ref={mountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
        ) : (
          <div className="flex h-full items-center justify-center p-8 text-center text-sm text-paper/70">
            Interactive 3D vault visualization requires WebGL.
          </div>
        )}

        <div className="pointer-events-none absolute top-5 left-6 hidden rounded-full bg-paper/8 px-3 py-1 text-[11px] text-paper/75 backdrop-blur-md sm:block">
          Public Team Vault
        </div>
        <div className="pointer-events-none absolute top-5 left-1/2 hidden -translate-x-1/2 rounded-full bg-paper/10 px-3.5 py-1 text-[11px] font-medium text-paper backdrop-blur-md sm:block">
          Your Local AI Model
        </div>
        <div className="pointer-events-none absolute top-5 right-6 hidden rounded-full bg-paper/8 px-3 py-1 text-[11px] text-paper/75 backdrop-blur-md sm:block">
          {mode === "isolate"
            ? "Executive Vault · Locked"
            : mode === "erase"
            ? "Executive Vault · Erased"
            : "Executive Vault · Active"}
        </div>
      </div>

      {/* Bottom Caption Bar */}
      <div className="grid grid-cols-1 gap-6 border-t border-paper/10 bg-[#0F1115] px-6 py-5 sm:px-8 lg:grid-cols-12 lg:items-center">
        <div className="lg:col-span-9">
          <div className="text-[15px] font-semibold text-paper">{activeInfo.headline}</div>
          <p className="mt-1 max-w-[66ch] text-sm leading-relaxed text-paper/68">
            {activeInfo.caption}
          </p>
        </div>
        <div className="border-t border-paper/10 pt-4 lg:col-span-3 lg:border-t-0 lg:border-l lg:pt-0 lg:pl-6">
          <div className="text-xs text-paper/55">{activeInfo.metricLabel}</div>
          <div className="mt-0.5 text-2xl font-semibold text-[#10B981] tabular-nums">
            {activeInfo.metricValue}
          </div>
        </div>
      </div>
    </div>
  );
}
