import type { MetadataRoute } from "next";

export default function robots(): MetadataRoute.Robots {
  return {
    rules: {
      userAgent: "*",
      allow: "/",
      disallow: ["/console", "/console/"],
    },
    sitemap: "https://engram-zero.vercel.app/sitemap.xml",
  };
}
