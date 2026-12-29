import { InputHTMLAttributes, useState } from "react";
import { Eye, EyeOff } from "lucide-react";

interface PasswordInputProps extends Omit<InputHTMLAttributes<HTMLInputElement>, "type"> {
  inputClassName?: string;
}

/** Password input with a rounded-square eye / eye-off button to toggle visibility. */
export default function PasswordInput({
  inputClassName = "",
  className = "",
  ...rest
}: PasswordInputProps) {
  const [visible, setVisible] = useState(false);

  return (
    <div className={`relative ${className}`}>
      <input
        {...rest}
        type={visible ? "text" : "password"}
        className={`w-full pr-10 ${inputClassName}`}
      />
      <button
        type="button"
        onClick={() => setVisible((v) => !v)}
        aria-label={visible ? "Hide password" : "Show password"}
        title={visible ? "Hide password" : "Show password"}
        className="absolute right-1.5 top-1/2 -translate-y-1/2 flex h-7 w-7 items-center justify-center rounded-lg border border-transparent text-slate-600 transition hover:border-blue-600/35 hover:bg-sky-50 hover:text-blue-700 focus:border-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-700/60 dark:text-slate-300 dark:hover:bg-sky-900/40 dark:hover:text-sky-300"
      >
        {visible ? <Eye className="h-4 w-4" /> : <EyeOff className="h-4 w-4" />}
      </button>
    </div>
  );
}
