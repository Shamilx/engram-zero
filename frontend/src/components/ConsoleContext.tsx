"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api, HealthResponse, Role, VaultSummary } from "@/lib/api";

interface ConsoleContextValue {
  health: HealthResponse | null;
  online: boolean;
  loadingHealth: boolean;
  role: Role;
  setRole: (role: Role) => void;
  vaults: VaultSummary[];
  totalRamMb: number;
  seeding: boolean;
  statusBanner: string | null;
  setStatusBanner: (msg: string | null) => void;
  refreshAll: (overrideRole?: Role) => Promise<void>;
  seedYcDemo: () => Promise<void>;
}

const ConsoleContext = createContext<ConsoleContextValue | null>(null);

export function ConsoleProvider({ children }: { children: React.ReactNode }) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [online, setOnline] = useState<boolean>(false);
  const [loadingHealth, setLoadingHealth] = useState<boolean>(true);
  const [role, setRoleState] = useState<Role>("executive");
  const [vaults, setVaults] = useState<VaultSummary[]>([]);
  const [seeding, setSeeding] = useState<boolean>(false);
  const [statusBanner, setStatusBanner] = useState<string | null>(null);

  const refreshAll = useCallback(
    async (overrideRole?: Role) => {
      const targetRole = overrideRole ?? role;
      try {
        const [h, v] = await Promise.all([api.health(), api.vaults(targetRole)]);
        setHealth(h);
        setVaults(v.vaults);
        setOnline(true);
      } catch {
        setOnline(false);
      } finally {
        setLoadingHealth(false);
      }
    },
    [role]
  );

  useEffect(() => {
    refreshAll(role);
  }, [role, refreshAll]);

  const setRole = useCallback((next: Role) => {
    setRoleState(next);
  }, []);

  const seedYcDemo = useCallback(async () => {
    setSeeding(true);
    setStatusBanner("Seeding public_ops and exec_mergers vaults on local weights...");
    try {
      const res = await api.seedDemo("balanced");
      setStatusBanner(
        `Seeded ${res.seeded} facts across public_ops and exec_mergers in ${(res.total_ms / 1000).toFixed(2)} s.`
      );
      await refreshAll();
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Failed to seed demo vaults.");
    } finally {
      setSeeding(false);
    }
  }, [refreshAll]);

  const totalRamMb = vaults.reduce((acc, v) => acc + (v.ram_mb || 0), 0);

  return (
    <ConsoleContext.Provider
      value={{
        health,
        online,
        loadingHealth,
        role,
        setRole,
        vaults,
        totalRamMb,
        seeding,
        statusBanner,
        setStatusBanner,
        refreshAll,
        seedYcDemo,
      }}
    >
      {children}
    </ConsoleContext.Provider>
  );
}

export function useConsole() {
  const ctx = useContext(ConsoleContext);
  if (!ctx) throw new Error("useConsole must be used inside ConsoleProvider");
  return ctx;
}
