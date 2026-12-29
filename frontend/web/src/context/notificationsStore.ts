export interface NotificationRecord {
  notification_id: number;
  title: string;
  detail: string;
  target_officer_id: string | null;
  priority: "info" | "important" | "urgent";
  created_by: string | null;
  is_active: boolean;
  created_at: string;
}

const LOCAL_NOTIFS_KEY = "finsight_local_notifications";
const READ_IDS_KEY = "finsight_read_notification_ids";

const DEFAULT_NOTIFICATIONS: NotificationRecord[] = [
  {
    notification_id: 1,
    title: "Credit Risk Cutoff Active",
    detail: "Home Credit screening threshold is calibrated at 10.0%.",
    target_officer_id: null,
    priority: "info",
    created_by: "ADMIN-01",
    is_active: true,
    created_at: new Date().toISOString(),
  },
  {
    notification_id: 2,
    title: "Underwriting Audit Reminder",
    detail: "Export PDF/CSV summaries for every finalized loan application.",
    target_officer_id: null,
    priority: "important",
    created_by: "ADMIN-01",
    is_active: true,
    created_at: new Date().toISOString(),
  },
];

export function getLocalNotifications(): NotificationRecord[] {
  try {
    const raw = localStorage.getItem(LOCAL_NOTIFS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) return parsed;
    }
  } catch {
    // ignore
  }
  saveLocalNotifications(DEFAULT_NOTIFICATIONS);
  return DEFAULT_NOTIFICATIONS;
}

export function saveLocalNotifications(items: NotificationRecord[]): void {
  try {
    localStorage.setItem(LOCAL_NOTIFS_KEY, JSON.stringify(items));
  } catch {
    // ignore
  }
}

export function getReadNotificationIds(): number[] {
  try {
    const raw = localStorage.getItem(READ_IDS_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

export function saveReadNotificationIds(ids: number[]): void {
  try {
    localStorage.setItem(READ_IDS_KEY, JSON.stringify(ids));
  } catch {
    // ignore
  }
}
