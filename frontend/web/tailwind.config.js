/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["'Inter'", "system-ui", "-apple-system", "BlinkMacSystemFont", "sans-serif"],
      },
      colors: {
        navy: {
          950: "#071426",
          900: "#0b1f3a",
          800: "#102d54",
          700: "#174278",
        },
        azure: {
          600: "#0284c7",
          500: "#0ea5e9",
          400: "#38bdf8",
          300: "#7dd3fc",
          100: "#e0f2fe",
          50: "#f0f9ff",
        },
      },
    },
  },
  plugins: [],
};
