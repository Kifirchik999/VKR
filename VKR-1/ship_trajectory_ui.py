from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


APP_TITLE = "Моделирование траектории движения судна"
DEFAULT_EXPORT_NAME = "ship_trajectory_export.csv"
DEFAULT_CONFIG_NAME = "ship_trajectory_config.json"


@dataclass
class ModelConfig:
    scenario_name: str = "Поворот с разгоном"
    duration: float = 180.0
    dt: float = 0.25
    ship_length: float = 120.0
    initial_speed: float = 3.0
    initial_heading_deg: float = 0.0
    manual_throttle: float = 0.65
    manual_rudder_deg: float = 0.0
    max_accel: float = 0.090
    max_brake: float = 0.120
    drag_linear: float = 0.016
    drag_quadratic: float = 0.0030
    nomoto_k: float = 0.055
    nomoto_t: float = 20.0
    yaw_nonlinearity: float = 0.90
    yaw_damping: float = 0.350
    rudder_limit_deg: float = 35.0
    rudder_rate_deg: float = 3.0
    rudder_time_constant: float = 4.5
    current_speed: float = 0.40
    current_direction_deg: float = 25.0
    wind_speed: float = 7.0
    wind_direction_deg: float = 80.0
    wind_drift_coeff: float = 0.015
    show_previous_run: bool = True
    show_vectors: bool = True


@dataclass
class SimulationResult:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    speed: np.ndarray
    heading: np.ndarray
    yaw_rate: np.ndarray
    rudder_cmd: np.ndarray
    rudder_actual: np.ndarray
    throttle_cmd: np.ndarray
    metrics: Dict[str, float | str]


class ScrollableFrame(ttk.Frame):
    def __init__(self, parent: tk.Widget) -> None:
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)

        self.inner.bind(
            "<Configure>",
            lambda event: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )

        self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.inner.bind("<Enter>", self._bind_mousewheel)
        self.inner.bind("<Leave>", self._unbind_mousewheel)

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self.window_id, width=event.width)

    def _on_mousewheel(self, event: tk.Event) -> None:
        delta = 0
        if hasattr(event, "delta") and event.delta:
            delta = int(-1 * (event.delta / 120))
        elif getattr(event, "num", None) == 4:
            delta = -1
        elif getattr(event, "num", None) == 5:
            delta = 1
        if delta:
            self.canvas.yview_scroll(delta, "units")

    def _bind_mousewheel(self, _event: tk.Event) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind_all("<Button-4>", self._on_mousewheel)
        self.canvas.bind_all("<Button-5>", self._on_mousewheel)

    def _unbind_mousewheel(self, _event: tk.Event) -> None:
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")


class ShipTrajectoryApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1560x940")
        self.minsize(1280, 760)

        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass

        self._configure_styles()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.vars: Dict[str, tk.Variable] = {}
        self.result: Optional[SimulationResult] = None
        self.previous_result: Optional[SimulationResult] = None
        self.animation_job: Optional[str] = None
        self.animation_index: int = 0
        self.sample_stride: int = 1

        self._build_menu()
        self._build_layout()
        self._create_variables()
        self._build_controls()
        self._build_tabs()
        self._set_defaults(ModelConfig())
        self.simulate_and_render(initial=True)

    def _configure_styles(self) -> None:
        self.configure(bg="#eef2f5")
        self.style.configure("TFrame", background="#eef2f5")
        self.style.configure("Card.TLabelframe", background="#f7f9fb")
        self.style.configure("Card.TLabelframe.Label", font=("Segoe UI", 10, "bold"))
        self.style.configure("Header.TLabel", font=("Segoe UI", 11, "bold"), background="#eef2f5")
        self.style.configure("Status.TLabel", padding=(8, 4), font=("Segoe UI", 9), background="#dfe7ef")
        self.style.configure("TButton", padding=(8, 5))
        self.style.configure("Treeview", rowheight=24)

    def _build_menu(self) -> None:
        menubar = tk.Menu(self)

        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Новая конфигурация", command=self.reset_to_defaults)
        file_menu.add_command(label="Загрузить настройки…", command=self.load_config)
        file_menu.add_command(label="Сохранить настройки…", command=self.save_config)
        file_menu.add_separator()
        file_menu.add_command(label="Экспорт CSV…", command=self.export_csv)
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.on_close)
        menubar.add_cascade(label="Файл", menu=file_menu)

        sim_menu = tk.Menu(menubar, tearoff=False)
        sim_menu.add_command(label="Рассчитать", command=self.simulate_and_render)
        sim_menu.add_command(label="Анимировать", command=self.start_animation)
        sim_menu.add_command(label="Остановить анимацию", command=self.stop_animation)
        menubar.add_cascade(label="Моделирование", menu=sim_menu)

        help_menu = tk.Menu(menubar, tearoff=False)
        help_menu.add_command(label="О модели", command=self.show_about)
        menubar.add_cascade(label="Справка", menu=help_menu)

        self.config(menu=menubar)

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        container = ttk.Frame(self, padding=8)
        container.grid(row=0, column=0, sticky="nsew")
        container.columnconfigure(1, weight=1)
        container.rowconfigure(0, weight=1)

        self.left_panel = ScrollableFrame(container)
        self.left_panel.grid(row=0, column=0, sticky="nsw", padx=(0, 8))
        self.left_panel.configure(width=380)

        self.right_panel = ttk.Frame(container)
        self.right_panel.grid(row=0, column=1, sticky="nsew")
        self.right_panel.columnconfigure(0, weight=1)
        self.right_panel.rowconfigure(0, weight=1)

        self.status_var = tk.StringVar(value="Готово к моделированию")
        self.status_label = ttk.Label(container, textvariable=self.status_var, style="Status.TLabel")
        self.status_label.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))

    def _create_variables(self) -> None:
        defaults = ModelConfig()
        for key, value in asdict(defaults).items():
            if isinstance(value, bool):
                self.vars[key] = tk.BooleanVar(value=value)
            elif isinstance(value, (int, float)):
                self.vars[key] = tk.DoubleVar(value=float(value))
            else:
                self.vars[key] = tk.StringVar(value=str(value))

    def _build_controls(self) -> None:
        root = self.left_panel.inner
        root.columnconfigure(0, weight=1)

        title = ttk.Label(root, text=APP_TITLE, style="Header.TLabel")
        title.grid(row=0, column=0, sticky="w", padx=4, pady=(4, 10))

        self._build_scenario_frame(root).grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        self._build_ship_frame(root).grid(row=2, column=0, sticky="ew", padx=4, pady=4)
        self._build_dynamics_frame(root).grid(row=3, column=0, sticky="ew", padx=4, pady=4)
        self._build_environment_frame(root).grid(row=4, column=0, sticky="ew", padx=4, pady=4)
        self._build_view_frame(root).grid(row=5, column=0, sticky="ew", padx=4, pady=4)
        self._build_action_frame(root).grid(row=6, column=0, sticky="ew", padx=4, pady=8)
        self._build_log_frame(root).grid(row=7, column=0, sticky="nsew", padx=4, pady=4)

    def _build_tabs(self) -> None:
        self.notebook = ttk.Notebook(self.right_panel)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        self.tab_trajectory = ttk.Frame(self.notebook)
        self.tab_dynamics = ttk.Frame(self.notebook)
        self.tab_metrics = ttk.Frame(self.notebook)
        self.tab_reference = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_trajectory, text="Траектория")
        self.notebook.add(self.tab_dynamics, text="Графики")
        self.notebook.add(self.tab_metrics, text="Метрики и данные")
        self.notebook.add(self.tab_reference, text="Примечания")

        self._build_trajectory_tab()
        self._build_dynamics_tab()
        self._build_metrics_tab()
        self._build_reference_tab()

    def _build_scenario_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Сценарий и интегрирование", style="Card.TLabelframe", padding=10)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Готовый сценарий").grid(row=0, column=0, sticky="w", pady=2)
        self.scenario_combo = ttk.Combobox(
            frame,
            textvariable=self.vars["scenario_name"],
            values=list(self.scenario_presets().keys()),
            state="readonly",
        )
        self.scenario_combo.grid(row=0, column=1, sticky="ew", pady=2)

        ttk.Button(frame, text="Применить шаблон", command=self.apply_selected_preset).grid(
            row=0, column=2, sticky="ew", padx=(6, 0)
        )

        self._spin_row(frame, 1, "Длительность, с", "duration", 30, 1200, 5)
        self._spin_row(frame, 2, "Шаг интегрирования, с", "dt", 0.05, 2.0, 0.05)
        self._spin_row(frame, 3, "Ручной throttle [-1..1]", "manual_throttle", -1.0, 1.0, 0.05)
        self._spin_row(frame, 4, "Ручной руль, °", "manual_rudder_deg", -35.0, 35.0, 1.0)
        return frame

    def _build_ship_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Судно и начальные условия", style="Card.TLabelframe", padding=10)
        frame.columnconfigure(1, weight=1)
        self._spin_row(frame, 0, "Длина судна, м", "ship_length", 20.0, 400.0, 1.0)
        self._spin_row(frame, 1, "Начальная скорость, м/с", "initial_speed", 0.0, 20.0, 0.1)
        self._spin_row(frame, 2, "Начальный курс, °", "initial_heading_deg", -180.0, 180.0, 1.0)
        self._spin_row(frame, 3, "Макс. разгон, м/с²", "max_accel", 0.01, 1.0, 0.005)
        self._spin_row(frame, 4, "Макс. торможение, м/с²", "max_brake", 0.01, 2.0, 0.005)
        self._spin_row(frame, 5, "Линейное сопротивление", "drag_linear", 0.0, 0.2, 0.001)
        self._spin_row(frame, 6, "Квадратичное сопротивление", "drag_quadratic", 0.0, 0.05, 0.0005)
        return frame

    def _build_dynamics_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Нелинейная динамика циркуляции", style="Card.TLabelframe", padding=10)
        frame.columnconfigure(1, weight=1)
        self._spin_row(frame, 0, "Коэффициент Nomoto K", "nomoto_k", 0.001, 0.2, 0.001)
        self._spin_row(frame, 1, "Постоянная времени T, с", "nomoto_t", 1.0, 120.0, 0.5)
        self._spin_row(frame, 2, "Нелинейность рыскания", "yaw_nonlinearity", 0.0, 3.0, 0.05)
        self._spin_row(frame, 3, "Демпфирование рыскания", "yaw_damping", 0.0, 2.0, 0.01)
        self._spin_row(frame, 4, "Ограничение руля, °", "rudder_limit_deg", 5.0, 45.0, 1.0)
        self._spin_row(frame, 5, "Скорость руля, °/с", "rudder_rate_deg", 0.5, 15.0, 0.5)
        self._spin_row(frame, 6, "Постоянная привода руля, с", "rudder_time_constant", 0.5, 20.0, 0.5)
        return frame

    def _build_environment_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Внешняя среда", style="Card.TLabelframe", padding=10)
        frame.columnconfigure(1, weight=1)
        self._spin_row(frame, 0, "Скорость течения, м/с", "current_speed", 0.0, 5.0, 0.05)
        self._spin_row(frame, 1, "Направление течения, °", "current_direction_deg", -180.0, 180.0, 1.0)
        self._spin_row(frame, 2, "Скорость ветра, м/с", "wind_speed", 0.0, 40.0, 0.5)
        self._spin_row(frame, 3, "Направление ветра, °", "wind_direction_deg", -180.0, 180.0, 1.0)
        self._spin_row(frame, 4, "Коэф. ветрового дрейфа", "wind_drift_coeff", 0.0, 0.1, 0.001)
        return frame

    def _build_view_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Отображение", style="Card.TLabelframe", padding=10)
        ttk.Checkbutton(frame, text="Показывать предыдущий прогон", variable=self.vars["show_previous_run"]).grid(
            row=0, column=0, sticky="w", pady=2
        )
        ttk.Checkbutton(frame, text="Стрелки курса на траектории", variable=self.vars["show_vectors"]).grid(
            row=1, column=0, sticky="w", pady=2
        )
        ttk.Label(
            frame,
            text="Сценарии содержат готовые законы изменения руля и тяги:\nразгон, торможение, циркуляция, змейка и швартовка.",
            justify="left",
        ).grid(row=2, column=0, sticky="w", pady=(6, 0))
        return frame

    def _build_action_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Действия", style="Card.TLabelframe", padding=10)
        frame.columnconfigure((0, 1), weight=1)
        ttk.Button(frame, text="Рассчитать", command=self.simulate_and_render).grid(row=0, column=0, sticky="ew", pady=3, padx=2)
        ttk.Button(frame, text="Анимация", command=self.start_animation).grid(row=0, column=1, sticky="ew", pady=3, padx=2)
        ttk.Button(frame, text="Остановить", command=self.stop_animation).grid(row=1, column=0, sticky="ew", pady=3, padx=2)
        ttk.Button(frame, text="Сброс", command=self.reset_to_defaults).grid(row=1, column=1, sticky="ew", pady=3, padx=2)
        ttk.Button(frame, text="Сохранить JSON", command=self.save_config).grid(row=2, column=0, sticky="ew", pady=3, padx=2)
        ttk.Button(frame, text="Экспорт CSV", command=self.export_csv).grid(row=2, column=1, sticky="ew", pady=3, padx=2)
        return frame

    def _build_log_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Журнал", style="Card.TLabelframe", padding=10)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(frame, height=12, wrap="word", relief="flat", bg="#fdfefe")
        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log("Приложение инициализировано.")
        return frame

    def _build_trajectory_tab(self) -> None:
        self.tab_trajectory.columnconfigure(0, weight=1)
        self.tab_trajectory.rowconfigure(0, weight=1)

        self.fig_trajectory = Figure(figsize=(8.0, 6.0), dpi=100)
        self.ax_trajectory = self.fig_trajectory.add_subplot(111)
        self.ax_trajectory.set_title("Траектория движения судна")
        self.ax_trajectory.set_xlabel("X, м")
        self.ax_trajectory.set_ylabel("Y, м")
        self.ax_trajectory.grid(True, alpha=0.35)
        self.canvas_trajectory = FigureCanvasTkAgg(self.fig_trajectory, master=self.tab_trajectory)
        self.canvas_trajectory.draw()
        self.canvas_trajectory.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        toolbar_frame = ttk.Frame(self.tab_trajectory)
        toolbar_frame.grid(row=1, column=0, sticky="ew")
        self.toolbar = NavigationToolbar2Tk(self.canvas_trajectory, toolbar_frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="left", fill="x")

    def _build_dynamics_tab(self) -> None:
        self.tab_dynamics.columnconfigure(0, weight=1)
        self.tab_dynamics.rowconfigure(0, weight=1)

        self.fig_dynamics = Figure(figsize=(8.0, 8.0), dpi=100)
        self.ax_speed = self.fig_dynamics.add_subplot(411)
        self.ax_heading = self.fig_dynamics.add_subplot(412)
        self.ax_yaw = self.fig_dynamics.add_subplot(413)
        self.ax_controls = self.fig_dynamics.add_subplot(414)
        self.fig_dynamics.tight_layout(pad=1.6)
        self.canvas_dynamics = FigureCanvasTkAgg(self.fig_dynamics, master=self.tab_dynamics)
        self.canvas_dynamics.draw()
        self.canvas_dynamics.get_tk_widget().grid(row=0, column=0, sticky="nsew")

    def _build_metrics_tab(self) -> None:
        self.tab_metrics.columnconfigure(0, weight=1)
        self.tab_metrics.columnconfigure(1, weight=1)
        self.tab_metrics.rowconfigure(1, weight=1)

        top_frame = ttk.Frame(self.tab_metrics, padding=8)
        top_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        top_frame.columnconfigure(0, weight=1)
        top_frame.columnconfigure(1, weight=1)

        metrics_frame = ttk.LabelFrame(top_frame, text="Расчётные показатели", padding=8)
        metrics_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.metrics_tree = ttk.Treeview(metrics_frame, columns=("name", "value"), show="headings", height=12)
        self.metrics_tree.heading("name", text="Показатель")
        self.metrics_tree.heading("value", text="Значение")
        self.metrics_tree.column("name", width=230, anchor="w")
        self.metrics_tree.column("value", width=170, anchor="e")
        self.metrics_tree.pack(fill="both", expand=True)

        summary_frame = ttk.LabelFrame(top_frame, text="Краткое описание прогона", padding=8)
        summary_frame.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.summary_text = tk.Text(summary_frame, height=12, wrap="word", relief="flat", bg="#fdfefe")
        self.summary_text.pack(fill="both", expand=True)

        data_frame = ttk.LabelFrame(self.tab_metrics, text="Выборка точек траектории", padding=8)
        data_frame.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=8, pady=(0, 8))
        data_frame.columnconfigure(0, weight=1)
        data_frame.rowconfigure(0, weight=1)

        columns = ("t", "x", "y", "v", "psi", "r", "delta", "thr")
        self.sample_tree = ttk.Treeview(data_frame, columns=columns, show="headings")
        headings = {
            "t": "t, c",
            "x": "X, м",
            "y": "Y, м",
            "v": "V, м/с",
            "psi": "Курс, °",
            "r": "Yaw rate, °/с",
            "delta": "Руль, °",
            "thr": "Throttle",
        }
        widths = {"t": 80, "x": 100, "y": 100, "v": 95, "psi": 95, "r": 95, "delta": 95, "thr": 85}
        for col in columns:
            self.sample_tree.heading(col, text=headings[col])
            self.sample_tree.column(col, width=widths[col], anchor="center")
        yscroll = ttk.Scrollbar(data_frame, orient="vertical", command=self.sample_tree.yview)
        xscroll = ttk.Scrollbar(data_frame, orient="horizontal", command=self.sample_tree.xview)
        self.sample_tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.sample_tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")

    def _build_reference_tab(self) -> None:
        self.tab_reference.columnconfigure(0, weight=1)
        self.tab_reference.rowconfigure(0, weight=1)
        text = tk.Text(self.tab_reference, wrap="word", relief="flat", bg="#fdfefe", padx=16, pady=16)
        text.grid(row=0, column=0, sticky="nsew")
        note = (
            "Это демонстрационная заготовка интерфейса для темы прогнозирования траектории движения судна.\n\n"
            "Что реализовано:\n"
            "• нелинейная yaw-динамика на базе упрощённой Nomoto-подобной модели;\n"
            "• ограничение и инерционность перекладки руля;\n"
            "• разгон и торможение с линейным и квадратичным сопротивлением;\n"
            "• влияние течения и ветрового дрейфа;\n"
            "• сценарии: разгон, торможение, циркуляция, змейка, швартовка;\n"
            "• экспорт CSV, сохранение/загрузка настроек JSON, анимация результата.\n\n"
            "Под проект диплома/курсовой можно расширить: MMG-модель, идентификацию параметров, \n"
            "работу с AIS/реальными треками, Kalman/UKF-фильтрацию и прогноз с ML-моделью."
        )
        text.insert("1.0", note)
        text.configure(state="disabled")

    def _spin_row(
        self,
        parent: ttk.LabelFrame,
        row: int,
        label: str,
        key: str,
        min_value: float,
        max_value: float,
        increment: float,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=2)
        spin = ttk.Spinbox(
            parent,
            textvariable=self.vars[key],
            from_=min_value,
            to=max_value,
            increment=increment,
            width=12,
            justify="right",
        )
        spin.grid(row=row, column=1, sticky="ew", pady=2)

    def scenario_presets(self) -> Dict[str, Dict[str, float]]:
        return {
            "Ручной режим": {
                "manual_throttle": 0.55,
                "manual_rudder_deg": 0.0,
                "duration": 150.0,
                "initial_speed": 3.0,
                "current_speed": 0.30,
            },
            "Поворот с разгоном": {
                "manual_throttle": 0.70,
                "manual_rudder_deg": 18.0,
                "duration": 180.0,
                "initial_speed": 2.5,
                "current_speed": 0.40,
                "wind_speed": 7.0,
            },
            "Экстренное торможение": {
                "manual_throttle": 0.85,
                "manual_rudder_deg": 0.0,
                "duration": 140.0,
                "initial_speed": 6.0,
                "current_speed": 0.20,
                "wind_speed": 4.0,
            },
            "Циркуляция вправо": {
                "manual_throttle": 0.62,
                "manual_rudder_deg": 25.0,
                "duration": 220.0,
                "initial_speed": 4.2,
                "yaw_nonlinearity": 1.05,
            },
            "Змейка": {
                "manual_throttle": 0.58,
                "manual_rudder_deg": 22.0,
                "duration": 210.0,
                "initial_speed": 4.0,
                "wind_speed": 5.0,
            },
            "Швартовочный манёвр": {
                "manual_throttle": 0.20,
                "manual_rudder_deg": 12.0,
                "duration": 120.0,
                "initial_speed": 1.2,
                "current_speed": 0.15,
                "wind_speed": 2.0,
            },
        }

    def apply_selected_preset(self) -> None:
        name = self.vars["scenario_name"].get()
        presets = self.scenario_presets()
        if name not in presets:
            messagebox.showwarning("Сценарий", "Не удалось найти выбранный шаблон.")
            return
        for key, value in presets[name].items():
            self.vars[key].set(value)
        self.log(f"Применён шаблон сценария: {name}")
        self.status_var.set(f"Шаблон '{name}' применён")

    def reset_to_defaults(self) -> None:
        self.stop_animation()
        self._set_defaults(ModelConfig())
        self.log("Выполнен сброс к параметрам по умолчанию.")
        self.simulate_and_render()

    def _set_defaults(self, config: ModelConfig) -> None:
        for key, value in asdict(config).items():
            if key in self.vars:
                self.vars[key].set(value)

    def current_config(self) -> ModelConfig:
        try:
            data: Dict[str, object] = {}
            for key, variable in self.vars.items():
                value = variable.get()
                data[key] = value
            return ModelConfig(**data)  # type: ignore[arg-type]
        except tk.TclError as exc:
            raise ValueError(f"Некорректное значение в форме: {exc}") from exc

    def show_about(self) -> None:
        messagebox.showinfo(
            "О приложении",
            "Демонстрационный desktop-интерфейс для моделирования траектории судна.\n\n"
            "Поддерживает нелинейную yaw-динамику, ограничение руля, разгон/торможение,\n"
            "влияние течения и ветра, экспорт CSV и сохранение конфигурации.",
        )

    def save_config(self) -> None:
        try:
            config = self.current_config()
        except ValueError as exc:
            messagebox.showerror("Ошибка", str(exc))
            return

        path = filedialog.asksaveasfilename(
            title="Сохранить конфигурацию",
            defaultextension=".json",
            initialfile=DEFAULT_CONFIG_NAME,
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        Path(path).write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8")
        self.log(f"Конфигурация сохранена: {path}")
        self.status_var.set(f"Конфигурация сохранена: {Path(path).name}")

    def load_config(self) -> None:
        path = filedialog.askopenfilename(
            title="Загрузить конфигурацию",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            config = ModelConfig(**data)
        except Exception as exc:
            messagebox.showerror("Ошибка", f"Не удалось загрузить настройки:\n{exc}")
            return
        self._set_defaults(config)
        self.log(f"Конфигурация загружена: {path}")
        self.simulate_and_render()

    def export_csv(self) -> None:
        if self.result is None:
            messagebox.showwarning("Экспорт", "Сначала выполните моделирование.")
            return

        path = filedialog.asksaveasfilename(
            title="Экспорт в CSV",
            defaultextension=".csv",
            initialfile=DEFAULT_EXPORT_NAME,
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return

        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(["t_s", "x_m", "y_m", "speed_mps", "heading_deg", "yaw_rate_deg_s", "rudder_cmd_deg", "rudder_deg", "throttle"])
            for i in range(len(self.result.t)):
                writer.writerow(
                    [
                        f"{self.result.t[i]:.3f}",
                        f"{self.result.x[i]:.3f}",
                        f"{self.result.y[i]:.3f}",
                        f"{self.result.speed[i]:.3f}",
                        f"{np.degrees(self.result.heading[i]):.3f}",
                        f"{np.degrees(self.result.yaw_rate[i]):.4f}",
                        f"{self.result.rudder_cmd[i]:.3f}",
                        f"{self.result.rudder_actual[i]:.3f}",
                        f"{self.result.throttle_cmd[i]:.3f}",
                    ]
                )
        self.log(f"CSV экспортирован: {path}")
        self.status_var.set(f"CSV экспортирован: {Path(path).name}")

    def simulate_and_render(self, initial: bool = False) -> None:
        self.stop_animation()
        try:
            config = self.current_config()
            if config.dt <= 0:
                raise ValueError("Шаг интегрирования должен быть > 0")
            if config.duration <= config.dt:
                raise ValueError("Длительность должна быть больше шага интегрирования")
            if config.ship_length <= 1:
                raise ValueError("Длина судна должна быть больше 1 м")
        except ValueError as exc:
            messagebox.showerror("Ошибка параметров", str(exc))
            return

        if self.result is not None:
            self.previous_result = self.result

        self.result = self.run_simulation(config)
        self.sample_stride = max(1, int(round(max(1.0, config.duration / 35) / config.dt)))

        self.draw_trajectory(self.result)
        self.draw_dynamics(self.result)
        self.fill_metrics(self.result)
        self.fill_samples(self.result)
        self.write_summary(self.result, config)

        message = f"Моделирование завершено: {len(self.result.t)} точек, сценарий '{config.scenario_name}'."
        self.status_var.set(message)
        self.log(message)
        if not initial:
            self.notebook.select(self.tab_trajectory)

    def run_simulation(self, config: ModelConfig) -> SimulationResult:
        n_steps = int(config.duration / config.dt) + 1
        t = np.linspace(0.0, config.duration, n_steps)
        x = np.zeros(n_steps)
        y = np.zeros(n_steps)
        speed = np.zeros(n_steps)
        heading = np.zeros(n_steps)
        yaw_rate = np.zeros(n_steps)
        rudder_cmd = np.zeros(n_steps)
        rudder_actual = np.zeros(n_steps)
        throttle_cmd = np.zeros(n_steps)

        speed[0] = max(0.0, config.initial_speed)
        heading[0] = math.radians(config.initial_heading_deg)

        delta_max = math.radians(config.rudder_limit_deg)
        rudder_rate_limit = math.radians(config.rudder_rate_deg)

        current_vx, current_vy = self._vector_from_speed_direction(config.current_speed, config.current_direction_deg)
        wind_vx, wind_vy = self._vector_from_speed_direction(config.wind_speed, config.wind_direction_deg)

        for i in range(n_steps - 1):
            time_s = t[i]
            throttle, rudder_setpoint_deg = self.control_law(config, time_s)
            throttle = float(np.clip(throttle, -1.0, 1.0))
            rudder_cmd[i] = float(np.clip(rudder_setpoint_deg, -config.rudder_limit_deg, config.rudder_limit_deg))
            throttle_cmd[i] = throttle

            # Привод руля: инерция + ограничение скорости перекладки.
            desired_delta = math.radians(rudder_cmd[i])
            raw_delta_dot = (desired_delta - rudder_actual[i]) / max(config.rudder_time_constant, 1e-6)
            delta_dot = float(np.clip(raw_delta_dot, -rudder_rate_limit, rudder_rate_limit))
            next_delta = rudder_actual[i] + delta_dot * config.dt
            rudder_actual[i + 1] = float(np.clip(next_delta, -delta_max, delta_max))

            # Продольная динамика: тяга + торможение + сопротивление.
            available_longitudinal = config.max_accel if throttle >= 0 else config.max_brake
            thrust_acc = throttle * available_longitudinal
            drag = config.drag_linear * speed[i] + config.drag_quadratic * speed[i] * abs(speed[i])
            speed_dot = thrust_acc - drag
            speed[i + 1] = max(0.0, speed[i] + speed_dot * config.dt)

            # Нелинейная yaw-динамика по мотивам 1-го порядка Nomoto.
            delta_ratio = abs(rudder_actual[i]) / max(delta_max, 1e-6)
            speed_factor = math.tanh(speed[i] / 5.0)
            k_eff = config.nomoto_k * (1.0 + config.yaw_nonlinearity * speed_factor) * (1.0 + 0.20 * delta_ratio)
            t_eff = config.nomoto_t / max(0.35, 1.0 + 0.35 * math.sqrt(max(speed[i], 0.0)))
            nonlinear_damping = config.yaw_damping * yaw_rate[i] * abs(yaw_rate[i])
            accel_coupling = 0.035 * speed_dot * math.sin(rudder_actual[i])
            yaw_dot = (k_eff * rudder_actual[i] - yaw_rate[i]) / max(t_eff, 1e-6) - nonlinear_damping + accel_coupling
            yaw_rate[i + 1] = yaw_rate[i] + yaw_dot * config.dt
            heading[i + 1] = heading[i] + yaw_rate[i + 1] * config.dt

            # Движение по координатам с учётом течения и ветрового дрейфа.
            wind_drift_vx = config.wind_drift_coeff * wind_vx
            wind_drift_vy = config.wind_drift_coeff * wind_vy
            body_vx = speed[i + 1] * math.cos(heading[i + 1])
            body_vy = speed[i + 1] * math.sin(heading[i + 1])
            x[i + 1] = x[i] + (body_vx + current_vx + wind_drift_vx) * config.dt
            y[i + 1] = y[i] + (body_vy + current_vy + wind_drift_vy) * config.dt

        rudder_cmd[-1] = rudder_cmd[-2]
        throttle_cmd[-1] = throttle_cmd[-2]

        metrics = self.compute_metrics(config, t, x, y, speed, heading, yaw_rate, np.degrees(rudder_actual), throttle_cmd)
        return SimulationResult(t, x, y, speed, heading, yaw_rate, rudder_cmd, np.degrees(rudder_actual), throttle_cmd, metrics)

    def control_law(self, config: ModelConfig, t: float) -> Tuple[float, float]:
        scenario = config.scenario_name
        if scenario == "Ручной режим":
            return config.manual_throttle, config.manual_rudder_deg

        if scenario == "Поворот с разгоном":
            throttle = 0.78 if t < 45 else 0.48
            rudder = 0.0 if t < 12 else 18.0
            return throttle, rudder

        if scenario == "Экстренное торможение":
            throttle = 0.85 if t < 18 else -1.0
            rudder = 0.0 if t < 28 else 6.0 * math.sin((t - 28) / 6.0)
            return throttle, rudder

        if scenario == "Циркуляция вправо":
            throttle = 0.62
            rudder = 0.0 if t < 10 else 25.0
            return throttle, rudder

        if scenario == "Змейка":
            throttle = 0.58
            if t < 12:
                rudder = 0.0
            else:
                period = 22.0
                phase = int((t - 12) // period)
                rudder = 22.0 if phase % 2 == 0 else -22.0
            return throttle, rudder

        if scenario == "Швартовочный манёвр":
            if t < 18:
                return 0.28, 10.0
            if t < 40:
                return 0.12, -12.0
            if t < 70:
                return -0.20, 8.0
            if t < 95:
                return 0.08, -6.0
            return 0.0, 0.0

        return config.manual_throttle, config.manual_rudder_deg

    def compute_metrics(
        self,
        config: ModelConfig,
        t: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        speed: np.ndarray,
        heading: np.ndarray,
        yaw_rate: np.ndarray,
        rudder_actual_deg: np.ndarray,
        throttle_cmd: np.ndarray,
    ) -> Dict[str, float | str]:
        dx = np.diff(x)
        dy = np.diff(y)
        path_length = float(np.sum(np.hypot(dx, dy)))
        final_offset = float(np.hypot(x[-1], y[-1]))
        max_speed = float(np.max(speed))
        mean_speed = float(np.mean(speed))
        heading_change = float(np.degrees(np.unwrap(heading)[-1] - np.unwrap(heading)[0]))

        valid = np.abs(yaw_rate) > math.radians(0.05)
        turning_radius = np.full_like(speed, np.nan)
        turning_radius[valid] = speed[valid] / np.abs(yaw_rate[valid])
        min_radius = float(np.nanmin(turning_radius)) if np.any(valid) else float("nan")
        tactical_diameter = float(2.0 * min_radius) if np.isfinite(min_radius) else float("nan")

        rudder_idx = np.where(np.abs(rudder_actual_deg) > 5.0)[0]
        if len(rudder_idx) > 0:
            idx0 = int(rudder_idx[0])
            advance = float(x[idx0:].max() - x[idx0])
            transfer = float(np.max(np.abs(y[idx0:] - y[idx0])))
        else:
            advance = float("nan")
            transfer = float("nan")

        brake_idx = np.where(throttle_cmd < -0.2)[0]
        if len(brake_idx) > 0:
            start = int(brake_idx[0])
            stop_candidates = np.where(speed[start:] < 0.2)[0]
            if len(stop_candidates) > 0:
                stop_idx = start + int(stop_candidates[0])
                stopping_distance = float(np.sum(np.hypot(np.diff(x[start:stop_idx + 1]), np.diff(y[start:stop_idx + 1]))))
                stopping_time = float(t[stop_idx] - t[start])
            else:
                stopping_distance = float("nan")
                stopping_time = float("nan")
        else:
            stopping_distance = float("nan")
            stopping_time = float("nan")

        metrics: Dict[str, float | str] = {
            "Сценарий": config.scenario_name,
            "Точек расчёта": int(len(t)),
            "Длина пути, м": path_length,
            "Итоговое смещение, м": final_offset,
            "Максимальная скорость, м/с": max_speed,
            "Средняя скорость, м/с": mean_speed,
            "Изменение курса, °": heading_change,
            "Минимальный радиус циркуляции, м": min_radius,
            "Оценка тактического диаметра, м": tactical_diameter,
            "Advance, м": advance,
            "Transfer, м": transfer,
            "Тормозной путь, м": stopping_distance,
            "Время торможения, с": stopping_time,
            "Макс. yaw rate, °/с": float(np.degrees(np.max(np.abs(yaw_rate)))),
            "Конечная скорость, м/с": float(speed[-1]),
            "Конечный X, м": float(x[-1]),
            "Конечный Y, м": float(y[-1]),
        }
        return metrics

    def draw_trajectory(self, result: SimulationResult, upto: Optional[int] = None) -> None:
        upto = upto if upto is not None else len(result.t) - 1
        self.ax_trajectory.clear()
        self.ax_trajectory.set_title("Траектория движения судна")
        self.ax_trajectory.set_xlabel("X, м")
        self.ax_trajectory.set_ylabel("Y, м")
        self.ax_trajectory.grid(True, alpha=0.35)
        self.ax_trajectory.set_aspect("equal", adjustable="datalim")

        if self.previous_result is not None and bool(self.vars["show_previous_run"].get()):
            self.ax_trajectory.plot(
                self.previous_result.x,
                self.previous_result.y,
                linestyle="--",
                linewidth=1.1,
                alpha=0.55,
                label="Предыдущий прогон",
            )

        self.ax_trajectory.plot(result.x[: upto + 1], result.y[: upto + 1], linewidth=2.0, label="Текущий прогон")
        self.ax_trajectory.scatter(result.x[0], result.y[0], s=45, marker="o", label="Старт")
        self.ax_trajectory.scatter(result.x[upto], result.y[upto], s=55, marker="X", label="Текущее/финиш")

        if bool(self.vars["show_vectors"].get()):
            stride = max(1, len(result.t) // 20)
            idx = np.arange(0, upto + 1, stride)
            vx = np.cos(result.heading[idx]) * np.maximum(result.speed[idx], 0.1)
            vy = np.sin(result.heading[idx]) * np.maximum(result.speed[idx], 0.1)
            self.ax_trajectory.quiver(result.x[idx], result.y[idx], vx, vy, angles="xy", scale_units="xy", scale=1.0, width=0.003, alpha=0.5)

        ship_len = float(self.vars["ship_length"].get())
        self._draw_ship_marker(result.x[upto], result.y[upto], result.heading[upto], ship_len)
        self.ax_trajectory.legend(loc="best")
        self.fig_trajectory.tight_layout()
        self.canvas_trajectory.draw_idle()

    def _draw_ship_marker(self, x: float, y: float, heading_rad: float, ship_length: float) -> None:
        scale = max(ship_length * 0.22, 8.0)
        points = np.array([[1.2, 0.0], [-0.8, 0.45], [-0.35, 0.0], [-0.8, -0.45], [1.2, 0.0]]) * scale
        rot = np.array(
            [
                [math.cos(heading_rad), -math.sin(heading_rad)],
                [math.sin(heading_rad), math.cos(heading_rad)],
            ]
        )
        rotated = points @ rot.T
        self.ax_trajectory.plot(x + rotated[:, 0], y + rotated[:, 1], linewidth=1.8)

    def draw_dynamics(self, result: SimulationResult) -> None:
        for axis in (self.ax_speed, self.ax_heading, self.ax_yaw, self.ax_controls):
            axis.clear()
            axis.grid(True, alpha=0.25)

        self.ax_speed.plot(result.t, result.speed, linewidth=1.9)
        self.ax_speed.set_ylabel("V, м/с")
        self.ax_speed.set_title("Скорость")

        self.ax_heading.plot(result.t, np.degrees(result.heading), linewidth=1.6)
        self.ax_heading.set_ylabel("Курс, °")
        self.ax_heading.set_title("Курс")

        self.ax_yaw.plot(result.t, np.degrees(result.yaw_rate), linewidth=1.6)
        self.ax_yaw.set_ylabel("Yaw rate, °/с")
        self.ax_yaw.set_title("Угловая скорость рыскания")

        self.ax_controls.plot(result.t, result.rudder_actual, linewidth=1.6, label="Факт. руль")
        self.ax_controls.plot(result.t, result.rudder_cmd, linewidth=1.2, linestyle="--", label="Команда руля")
        throttle_scaled = result.throttle_cmd * max(5.0, np.max(np.abs(result.rudder_actual)) if len(result.rudder_actual) else 5.0)
        self.ax_controls.plot(result.t, throttle_scaled, linewidth=1.4, label="Throttle (масштаб.)")
        self.ax_controls.set_ylabel("Управление")
        self.ax_controls.set_xlabel("Время, с")
        self.ax_controls.set_title("Руль и тяга")
        self.ax_controls.legend(loc="upper right")

        self.fig_dynamics.tight_layout(pad=1.5)
        self.canvas_dynamics.draw_idle()

    def fill_metrics(self, result: SimulationResult) -> None:
        for item in self.metrics_tree.get_children():
            self.metrics_tree.delete(item)
        for name, value in result.metrics.items():
            if isinstance(value, float):
                text = "—" if (math.isnan(value) or math.isinf(value)) else f"{value:,.3f}".replace(",", " ")
            else:
                text = str(value)
            self.metrics_tree.insert("", "end", values=(name, text))

    def fill_samples(self, result: SimulationResult) -> None:
        for item in self.sample_tree.get_children():
            self.sample_tree.delete(item)
        stride = max(1, len(result.t) // 80)
        for i in range(0, len(result.t), stride):
            self.sample_tree.insert(
                "",
                "end",
                values=(
                    f"{result.t[i]:.1f}",
                    f"{result.x[i]:.1f}",
                    f"{result.y[i]:.1f}",
                    f"{result.speed[i]:.2f}",
                    f"{np.degrees(result.heading[i]):.1f}",
                    f"{np.degrees(result.yaw_rate[i]):.2f}",
                    f"{result.rudder_actual[i]:.1f}",
                    f"{result.throttle_cmd[i]:.2f}",
                ),
            )

    def write_summary(self, result: SimulationResult, config: ModelConfig) -> None:
        self.summary_text.delete("1.0", "end")
        lines = [
            f"Сценарий: {config.scenario_name}",
            f"Длительность моделирования: {config.duration:.1f} с",
            f"Шаг интегрирования: {config.dt:.2f} с",
            f"Начальная скорость: {config.initial_speed:.2f} м/с",
            f"Nomoto K/T: {config.nomoto_k:.3f} / {config.nomoto_t:.1f}",
            f"Руль: ограничение {config.rudder_limit_deg:.0f}°, скорость {config.rudder_rate_deg:.1f}°/с",
            f"Течение: {config.current_speed:.2f} м/с, направление {config.current_direction_deg:.0f}°",
            f"Ветер: {config.wind_speed:.1f} м/с, направление {config.wind_direction_deg:.0f}°",
            "",
            "Ключевые выводы:",
        ]
        metrics = result.metrics
        lines.extend(
            [
                f"• Длина пути: {self._fmt_metric(metrics.get('Длина пути, м'))} м",
                f"• Максимальная скорость: {self._fmt_metric(metrics.get('Максимальная скорость, м/с'))} м/с",
                f"• Минимальный радиус циркуляции: {self._fmt_metric(metrics.get('Минимальный радиус циркуляции, м'))} м",
                f"• Изменение курса: {self._fmt_metric(metrics.get('Изменение курса, °'))} °",
                f"• Финальная точка: X={self._fmt_metric(metrics.get('Конечный X, м'))} м, Y={self._fmt_metric(metrics.get('Конечный Y, м'))} м",
            ]
        )
        if np.isfinite(float(metrics.get("Тормозной путь, м", float("nan")))):
            lines.append(f"• Тормозной путь: {self._fmt_metric(metrics.get('Тормозной путь, м'))} м")
        self.summary_text.insert("1.0", "\n".join(lines))

    def _fmt_metric(self, value: object) -> str:
        if isinstance(value, (int, float)):
            if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                return "—"
            return f"{float(value):.2f}"
        return str(value)

    def start_animation(self) -> None:
        if self.result is None:
            self.simulate_and_render()
            if self.result is None:
                return
        self.stop_animation()
        self.animation_index = 1
        self.notebook.select(self.tab_trajectory)
        self.status_var.set("Запущена анимация траектории")
        self._animate_step()

    def _animate_step(self) -> None:
        if self.result is None:
            return
        if self.animation_index >= len(self.result.t):
            self.stop_animation(update_status=False)
            self.draw_trajectory(self.result)
            self.status_var.set("Анимация завершена")
            return
        self.draw_trajectory(self.result, upto=self.animation_index)
        self.animation_index += self.sample_stride
        self.animation_job = self.after(35, self._animate_step)

    def stop_animation(self, update_status: bool = True) -> None:
        if self.animation_job is not None:
            self.after_cancel(self.animation_job)
            self.animation_job = None
            if update_status:
                self.status_var.set("Анимация остановлена")

    def on_close(self) -> None:
        self.stop_animation(update_status=False)
        self.destroy()

    def log(self, message: str) -> None:
        self.log_text.insert("end", f"• {message}\n")
        self.log_text.see("end")

    @staticmethod
    def _vector_from_speed_direction(speed: float, direction_deg: float) -> Tuple[float, float]:
        angle = math.radians(direction_deg)
        return speed * math.cos(angle), speed * math.sin(angle)


def main() -> None:
    app = ShipTrajectoryApp()
    app.mainloop()


if __name__ == "__main__":
    main()
