import type { Metadata } from "next";
import { JetBrains_Mono, Space_Grotesk } from "next/font/google";
import "./globals.css";

const spaceGrotesk = Space_Grotesk({
  subsets: ["latin"],
  variable: "--font-space-grotesk",
  weight: ["400", "500", "600", "700"],
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
  weight: ["400", "500", "600"],
});

export const metadata: Metadata = {
  title: "tiny-gpt — Decoder-Only Transformer Built from Scratch",
  description:
    "Interactive mini GPT Transformer implemented in pure TypeScript with pre-trained weights, live browser training, causal self-attention heatmaps, next-token probabilities, and embedding similarity.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${spaceGrotesk.variable} ${jetbrainsMono.variable}`}>
      <body className="min-h-screen antialiased selection:bg-[#f09a4e]/30 selection:text-[#f2efe9]">
        {children}
      </body>
    </html>
  );
}
