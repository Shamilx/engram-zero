"use client";

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { RotateCcw } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";

type StageMode = "write" | "isolate" | "erase";

const MODES: {
  id: StageMode;
  label: string;
  caption: string;
  stat: string;
}[] = [
  {
    id: "write",
    label: "Attach memory",
    caption: "Plug external RAM vaults into your local model with zero weight edits and zero extra prompt tokens.",
    stat: "0 weight edits",
  },
  {
    id: "isolate",
    label: "Isolate tenants",
    caption: "Mount private vaults only for authorized roles before generation starts. Unmounted data never loads.",
    stat: "0% cross-role leak",
  },
  {
    id: "erase",
    label: "Fast erase",
    caption: "Remove any saved fact immediately with no retraining and zero traces left behind.",
    stat: "Fast erase",
  },
];

export function EngramSculpture3D() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [mode, setMode] = useState<StageMode>("write");
  const modeRef = useRef<StageMode>("write");
  const [hasDragged, setHasDragged] = useState(false);
  const resetViewRef = useRef<(() => void) | null>(null);
  const prefersReduced = useReducedMotion();

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const prefersReducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const scene = new THREE.Scene();

    const width = container.clientWidth || 1120;
    const height = container.clientHeight || 420;

    const camera = new THREE.PerspectiveCamera(30, width / height, 0.1, 100);
    const updateCameraForAspect = (w: number, h: number) => {
      const aspect = w / Math.max(h, 1);
      camera.aspect = aspect;
      const vFovRad = THREE.MathUtils.degToRad(camera.fov);
      const neededZ = 9.2 / (2 * Math.tan(vFovRad / 2) * Math.max(aspect, 0.78));
      camera.position.set(0, aspect < 1.25 ? 1.75 : 1.45, Math.max(8.8, Math.min(16.2, neededZ)));
      camera.lookAt(0, 0.0, 0);
      camera.updateProjectionMatrix();
    };
    updateCameraForAspect(width, height);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: "high-performance",
      });
    } catch {
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.setClearColor(0xffffff, 0);
    container.appendChild(renderer.domElement);

    // Crisp Apple product photography studio lighting
    const ambient = new THREE.AmbientLight(0xffffff, 1.05);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xffffff, 2.2);
    keyLight.position.set(5, 9, 6);
    scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xe4e4e7, 1.1);
    fillLight.position.set(-7, 4, 4);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xffffff, 1.4);
    rimLight.position.set(0, -4, -6);
    scene.add(rimLight);

    const rig = new THREE.Group();
    scene.add(rig);

    // Subtle monochrome studio floor dial rings (seamless on pure white)
    const floorGroup = new THREE.Group();
    floorGroup.position.y = -1.72;
    [1.65, 2.75, 3.85].forEach((radius, idx) => {
      const pts: THREE.Vector3[] = [];
      const segs = 128;
      for (let i = 0; i <= segs; i++) {
        const theta = (i / segs) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(theta) * radius, 0, Math.sin(theta) * radius));
      }
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({
        color: 0x0a0a0a,
        transparent: true,
        opacity: idx === 0 ? 0.14 : idx === 1 ? 0.08 : 0.045,
      });
      floorGroup.add(new THREE.Line(geo, mat));
    });

    // Soft radial studio shadow disc under the central core
    const shadowCanvas = document.createElement("canvas");
    shadowCanvas.width = 256;
    shadowCanvas.height = 256;
    const sctx = shadowCanvas.getContext("2d");
    if (sctx) {
      const grad = sctx.createRadialGradient(128, 128, 12, 128, 128, 122);
      grad.addColorStop(0, "rgba(10,10,10,0.16)");
      grad.addColorStop(0.55, "rgba(10,10,10,0.05)");
      grad.addColorStop(1, "rgba(10,10,10,0)");
      sctx.fillStyle = grad;
      sctx.fillRect(0, 0, 256, 256);
      const shadowTex = new THREE.CanvasTexture(shadowCanvas);
      const shadowPlane = new THREE.Mesh(
        new THREE.PlaneGeometry(4.4, 4.4),
        new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false })
      );
      shadowPlane.rotation.x = -Math.PI / 2;
      shadowPlane.position.y = -0.01;
      floorGroup.add(shadowPlane);
    }
    rig.add(floorGroup);

    // Architectural tilted meridian rings around the sculpture
    const meridianMat = new THREE.LineBasicMaterial({
      color: 0x0a0a0a,
      transparent: true,
      opacity: 0.09,
    });
    const makeOrbitRing = (radius: number, rx: number, rz: number) => {
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i <= 128; i++) {
        const t = (i / 128) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(t) * radius, 0, Math.sin(t) * radius));
      }
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), meridianMat);
      line.rotation.set(rx, 0, rz);
      return line;
    };
    const orbitA = makeOrbitRing(2.35, 0.36, 0.24);
    const orbitB = makeOrbitRing(2.52, -0.28, -0.32);
    rig.add(orbitA);
    rig.add(orbitB);

    // CENTER MONUMENT: 16 precision-lathed matte black silicon wafer discs (Frozen LLM)
    const stackGroup = new THREE.Group();
    const layerCount = 16;
    const activeLayerIndex = 10;

    const waferGeo = new THREE.CylinderGeometry(1.24, 1.24, 0.03, 72);
    const activeWaferGeo = new THREE.CylinderGeometry(1.38, 1.38, 0.068, 72);

    const blackAluminumMat = new THREE.MeshStandardMaterial({
      color: 0x161618,
      roughness: 0.28,
      metalness: 0.62,
    });
    const ceramicWhiteMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.18,
      metalness: 0.08,
    });
    const darkRimMat = new THREE.LineBasicMaterial({
      color: 0x52525b,
      transparent: true,
      opacity: 0.38,
    });
    const activeRimMat = new THREE.LineBasicMaterial({
      color: 0x0a0a0a,
      transparent: true,
      opacity: 0.9,
    });

    const waferEdgeGeo = new THREE.EdgesGeometry(waferGeo, 28);
    const activeEdgeGeo = new THREE.EdgesGeometry(activeWaferGeo, 28);

    let activeLayerY = 0;
    let activeDiscMesh: THREE.Mesh | null = null;

    for (let i = 0; i < layerCount; i++) {
      const y = (i - (layerCount - 1) / 2) * 0.165;
      const isTarget = i === activeLayerIndex;
      if (isTarget) activeLayerY = y;

      const disc = new THREE.Mesh(
        isTarget ? activeWaferGeo : waferGeo,
        isTarget ? ceramicWhiteMat : blackAluminumMat
      );
      disc.position.y = y;

      const rim = new THREE.LineSegments(
        isTarget ? activeEdgeGeo : waferEdgeGeo,
        isTarget ? activeRimMat : darkRimMat
      );
      disc.add(rim);

      if (isTarget) {
        // Precision machined micro-tick dial around Layer 12 bezel
        const tickCount = 48;
        const tickPts: THREE.Vector3[] = [];
        for (let t = 0; t < tickCount; t++) {
          const angle = (t / tickCount) * Math.PI * 2;
          const r1 = 1.46;
          const r2 = t % 4 === 0 ? 1.56 : 1.51;
          tickPts.push(new THREE.Vector3(Math.cos(angle) * r1, 0, Math.sin(angle) * r1));
          tickPts.push(new THREE.Vector3(Math.cos(angle) * r2, 0, Math.sin(angle) * r2));
        }
        const tickGeo = new THREE.BufferGeometry().setFromPoints(tickPts);
        const ticks = new THREE.LineSegments(
          tickGeo,
          new THREE.LineBasicMaterial({ color: 0x0a0a0a, transparent: true, opacity: 0.65 })
        );
        disc.add(ticks);
        activeDiscMesh = disc;
      }

      stackGroup.add(disc);
    }

    // Central brushed steel core rod passing cleanly through the frozen stack
    const coreRod = new THREE.Mesh(
      new THREE.CylinderGeometry(0.16, 0.16, layerCount * 0.172, 32),
      new THREE.MeshStandardMaterial({ color: 0x09090b, roughness: 0.25, metalness: 0.7 })
    );
    stackGroup.add(coreRod);
    rig.add(stackGroup);

    // Helper: Machined monochrome RAM Vault blade assembly
    function createRamBladeAssembly(isExecutive: boolean) {
      const group = new THREE.Group();

      const frameGeo = new THREE.BoxGeometry(1.18, 1.18, 1.18);
      const frameEdges = new THREE.EdgesGeometry(frameGeo);
      const frameMat = new THREE.LineBasicMaterial({
        color: 0x0a0a0a,
        transparent: true,
        opacity: isExecutive ? 0.72 : 0.28,
      });
      const frame = new THREE.LineSegments(frameEdges, frameMat);
      group.add(frame);

      // 5 precision parallel memory fins
      const finGeo = new THREE.BoxGeometry(0.86, 0.08, 0.86);
      const finMat = new THREE.MeshStandardMaterial({
        color: isExecutive ? 0x111113 : 0xa1a1aa,
        roughness: 0.3,
        metalness: 0.45,
        transparent: true,
        opacity: isExecutive ? 0.92 : 0.32,
      });

      for (let f = -2; f <= 2; f++) {
        const fin = new THREE.Mesh(finGeo, finMat);
        fin.position.y = f * 0.19;
        group.add(fin);
      }

      // Live written fact core (pure jet-black solid monolith inside executive vault)
      let factBlock: THREE.Mesh | null = null;
      let factOutline: THREE.LineSegments | null = null;
      if (isExecutive) {
        const fGeo = new THREE.OctahedronGeometry(0.42, 0);
        const fMat = new THREE.MeshStandardMaterial({
          color: 0x0a0a0a,
          roughness: 0.18,
          metalness: 0.65,
          transparent: true,
          opacity: 1,
        });
        factBlock = new THREE.Mesh(fGeo, fMat);
        factBlock.add(
          new THREE.LineSegments(
            new THREE.EdgesGeometry(fGeo),
            new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.7 })
          )
        );
        group.add(factBlock);

        const outlineMat = new THREE.LineBasicMaterial({
          color: 0x0a0a0a,
          transparent: true,
          opacity: 0,
        });
        factOutline = new THREE.LineSegments(new THREE.EdgesGeometry(fGeo), outlineMat);
        group.add(factOutline);
      }

      return { group, frameMat, finMat, factBlock, factOutline };
    }

    const execVault = createRamBladeAssembly(true);
    execVault.group.position.set(-3.15, activeLayerY, 0.18);
    rig.add(execVault.group);

    const empVault = createRamBladeAssembly(false);
    empVault.group.position.set(3.15, activeLayerY, -0.18);
    rig.add(empVault.group);

    // Sweeping monochrome spline bridges connecting Layer 12 to left/right RAM vaults
    const leftCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-2.48, activeLayerY, 0.14),
      new THREE.Vector3(-1.95, activeLayerY + 0.34, 0.24),
      new THREE.Vector3(-1.46, activeLayerY, 0.04),
    ]);
    const leftBridgeGeo = new THREE.BufferGeometry().setFromPoints(leftCurve.getPoints(48));
    const leftBridgeMat = new THREE.LineBasicMaterial({
      color: 0x0a0a0a,
      transparent: true,
      opacity: 0.9,
    });
    rig.add(new THREE.Line(leftBridgeGeo, leftBridgeMat));

    const rightCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(1.46, activeLayerY, -0.04),
      new THREE.Vector3(1.95, activeLayerY + 0.3, -0.22),
      new THREE.Vector3(2.48, activeLayerY, -0.14),
    ]);
    const rightBridgeGeo = new THREE.BufferGeometry().setFromPoints(rightCurve.getPoints(48));
    const rightBridgeMat = new THREE.LineBasicMaterial({
      color: 0x71717a,
      transparent: true,
      opacity: 0.28,
    });
    rig.add(new THREE.Line(rightBridgeGeo, rightBridgeMat));

    // Crisp jet-black data pulses flowing along the active bridge
    const pulseGeo = new THREE.SphereGeometry(0.052, 20, 20);
    const pulseMat = new THREE.MeshBasicMaterial({
      color: 0x0a0a0a,
      transparent: true,
      opacity: 0.95,
    });
    const pulses = [0, 0.33, 0.66].map((offset) => {
      const m = new THREE.Mesh(pulseGeo, pulseMat);
      rig.add(m);
      return { mesh: m, offset };
    });

    // Smooth pointer drag & gentle mouse parallax
    let isDragging = false;
    let prevX = 0;
    let prevY = 0;
    let targetRotY = -0.26;
    let targetRotX = 0.14;
    let currentRotY = -0.26;
    let currentRotX = 0.14;
    let parallaxX = 0;
    let parallaxY = 0;
    let scrollFactor = 0;

    const onScroll = () => {
      const vh = Math.max(window.innerHeight, 600);
      scrollFactor = Math.max(0, Math.min(1, window.scrollY / vh));
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });

    resetViewRef.current = () => {
      targetRotY = -0.26;
      targetRotX = 0.14;
      setHasDragged(false);
    };

    const domEl = renderer.domElement;
    domEl.style.cursor = "grab";
    domEl.style.touchAction = "pan-y";

    const onPointerDown = (e: PointerEvent) => {
      isDragging = true;
      prevX = e.clientX;
      prevY = e.clientY;
      domEl.style.cursor = "grabbing";
      domEl.setPointerCapture(e.pointerId);
    };

    const onPointerMove = (e: PointerEvent) => {
      const rect = domEl.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / Math.max(rect.width, 1) - 0.5) * 2;
      const ny = ((e.clientY - rect.top) / Math.max(rect.height, 1) - 0.5) * 2;
      parallaxX = nx * 0.14;
      parallaxY = ny * 0.06;

      if (!isDragging) return;
      const dx = e.clientX - prevX;
      const dy = e.clientY - prevY;
      prevX = e.clientX;
      prevY = e.clientY;
      targetRotY += dx * 0.006;
      targetRotX = Math.max(-0.42, Math.min(0.58, targetRotX + dy * 0.0045));
      setHasDragged(true);
    };

    const onPointerUp = (e: PointerEvent) => {
      isDragging = false;
      domEl.style.cursor = "grab";
      if (domEl.hasPointerCapture(e.pointerId)) {
        domEl.releasePointerCapture(e.pointerId);
      }
    };

    domEl.addEventListener("pointerdown", onPointerDown);
    domEl.addEventListener("pointermove", onPointerMove);
    domEl.addEventListener("pointerup", onPointerUp);
    domEl.addEventListener("pointercancel", onPointerUp);

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(260, Math.floor(entry.contentRect.width));
        const h = Math.max(240, Math.floor(entry.contentRect.height));
        updateCameraForAspect(w, h);
        renderer.setSize(w, h);
      }
    });
    resizeObserver.observe(container);

    const clock = new THREE.Clock();
    let frameId = 0;

    const animate = () => {
      frameId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      const m = modeRef.current;

      const drift = prefersReducedMotion || isDragging ? 0 : Math.sin(t * 0.32) * 0.09;
      const scrollRotY = prefersReducedMotion ? 0 : scrollFactor * 0.72;
      const scrollRotX = prefersReducedMotion ? 0 : scrollFactor * 0.16;
      const scrollLiftY = prefersReducedMotion ? 0 : scrollFactor * 0.32;
      currentRotY += (targetRotY + drift + parallaxX + scrollRotY - currentRotY) * 0.07;
      currentRotX += (targetRotX + parallaxY + scrollRotX - currentRotX) * 0.07;
      rig.rotation.y = currentRotY;
      rig.rotation.x = currentRotX;
      rig.position.y += (scrollLiftY - rig.position.y) * 0.08;

      // Calm continuous orbital accents
      const spin = prefersReducedMotion ? 0 : t * 0.24;
      execVault.group.rotation.y = spin;
      empVault.group.rotation.y = -spin * 0.55;
      orbitA.rotation.y = spin * 0.35;
      orbitB.rotation.y = -spin * 0.25;
      if (activeDiscMesh && !prefersReducedMotion) {
        activeDiscMesh.rotation.y = t * 0.14;
      }

      // Choreography per state
      const execTargetX = m === "erase" ? -3.55 : -3.02;
      const empTargetX = m === "isolate" ? 4.05 : 3.15;
      execVault.group.position.x += (execTargetX - execVault.group.position.x) * 0.08;
      empVault.group.position.x += (empTargetX - empVault.group.position.x) * 0.08;

      const targetLeftOpacity = m === "erase" ? 0.08 : 0.88;
      const targetRightOpacity = m === "isolate" ? 0.04 : 0.24;
      leftBridgeMat.opacity += (targetLeftOpacity - leftBridgeMat.opacity) * 0.09;
      rightBridgeMat.opacity += (targetRightOpacity - rightBridgeMat.opacity) * 0.09;

      const targetExecFin = m === "erase" ? 0.14 : 0.88;
      const targetEmpFin = m === "isolate" ? 0.08 : 0.3;
      execVault.finMat.opacity += (targetExecFin - execVault.finMat.opacity) * 0.09;
      empVault.finMat.opacity += (targetEmpFin - empVault.finMat.opacity) * 0.09;

      const targetExecFrame = m === "erase" ? 0.28 : 0.78;
      const targetEmpFrame = m === "isolate" ? 0.12 : 0.3;
      execVault.frameMat.opacity += (targetExecFrame - execVault.frameMat.opacity) * 0.09;
      empVault.frameMat.opacity += (targetEmpFrame - empVault.frameMat.opacity) * 0.09;

      if (execVault.factBlock && execVault.factOutline) {
        const targetScale = m === "erase" ? 0.001 : 1;
        const s = execVault.factBlock.scale.x + (targetScale - execVault.factBlock.scale.x) * 0.12;
        execVault.factBlock.scale.set(s, s, s);
        execVault.factBlock.visible = s > 0.02;
        if (!prefersReducedMotion) {
          execVault.factBlock.rotation.y = t * 0.65;
          execVault.factBlock.rotation.z = t * 0.32;
        }

        const oMat = execVault.factOutline.material as THREE.LineBasicMaterial;
        const oTarget = m === "erase" ? 0.55 : 0;
        oMat.opacity += (oTarget - oMat.opacity) * 0.1;
      }

      // Data pulses flowing into Layer 12
      const pulseTarget = m === "erase" ? 0 : 0.92;
      pulseMat.opacity += (pulseTarget - pulseMat.opacity) * 0.1;
      pulses.forEach((p) => {
        const u = prefersReducedMotion ? p.offset : (t * 0.35 + p.offset) % 1;
        p.mesh.position.copy(leftCurve.getPoint(u));
        p.mesh.visible = pulseMat.opacity > 0.04;
      });

      renderer.render(scene, camera);
    };

    animate();

    return () => {
      cancelAnimationFrame(frameId);
      resizeObserver.disconnect();
      window.removeEventListener("scroll", onScroll);
      domEl.removeEventListener("pointerdown", onPointerDown);
      domEl.removeEventListener("pointermove", onPointerMove);
      domEl.removeEventListener("pointerup", onPointerUp);
      domEl.removeEventListener("pointercancel", onPointerUp);
      renderer.dispose();
      if (domEl.parentNode === container) {
        container.removeChild(domEl);
      }
    };
  }, []);

  const current = MODES.find((item) => item.id === mode) ?? MODES[0];

  return (
    <div className="w-full">
      {/* Full-bleed seamless 3D stage: zero border, zero box, floats directly on pure white */}
      <div className="relative h-[280px] w-full sm:h-[360px] lg:h-[460px]">
        <div
          ref={containerRef}
          className="h-full w-full"
          aria-label="Interactive 3D monochrome sculpture showing frozen LLM layers and detachable external RAM vaults"
        />

        {hasDragged ? (
          <button
            type="button"
            onClick={() => resetViewRef.current?.()}
            className="absolute right-4 top-3 inline-flex items-center gap-1.5 rounded-full border border-rule-2 bg-paper px-3 py-1.5 text-[12px] font-medium text-ink transition-colors duration-150 hover:border-ink"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset angle
          </button>
        ) : null}
      </div>

      {/* Minimal editorial hairline tabs below sculpture */}
      <div className="mt-1 flex flex-col items-center text-center">
        <div
          role="tablist"
          aria-label="Memory lifecycle stage"
          className="inline-flex items-center gap-6 border-b border-rule sm:gap-8"
        >
          {MODES.map((item) => {
            const active = item.id === mode;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setMode(item.id)}
                className={`relative rounded-md px-1 pb-3 text-[13px] font-medium transition-colors duration-150 sm:text-[13.5px] ${
                  active ? "text-ink" : "text-muted hover:text-ink"
                }`}
              >
                <span>{item.label}</span>
                {active ? (
                  <motion.span
                    layoutId="sculpture-mode-underline"
                    transition={
                      prefersReduced
                        ? { duration: 0 }
                        : { type: "spring", stiffness: 450, damping: 35 }
                    }
                    className="absolute inset-x-0 bottom-0 h-[1.5px] bg-ink"
                  />
                ) : null}
              </button>
            );
          })}
        </div>

        <div className="mt-3.5 min-h-[22px] max-w-lg">
          <AnimatePresence mode="wait" initial={false}>
            <motion.p
              key={current.id}
              initial={prefersReduced ? false : { opacity: 0, y: 5 }}
              animate={{ opacity: 1, y: 0 }}
              exit={prefersReduced ? { opacity: 0 } : { opacity: 0, y: -5 }}
              transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
              className="text-[13.5px] text-muted"
            >
              {current.caption}
            </motion.p>
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}
