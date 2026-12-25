import type { MetadataRoute } from "next";

const SITE_URL = "https://engram-zero.vercel.app";

export default function sitemap(): MetadataRoute.Sitemap {
  const routes = ["", "/benchmarks", "/docs", "/security", "/pricing"];
  const lastModified = new Date();

  return routes.map((route) => ({
    url: `${SITE_URL}${route}`,
    lastModified,
    changeFrequency: route === "" ? "weekly" : "monthly",
    priority: route === "" ? 1 : 0.8,
  }));
}
