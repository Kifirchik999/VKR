from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure


APP_TITLE = "Прогнозирование траектории движения судна — рабочий вариант"
DEFAULT_CONFIG_NAME = "ship_model_config.json"
DEFAULT_RESULT_NAME = "ship_simulation_result.csv"
DEFAULT_PROFILE_NAME = "ship_control_profile.csv"


@dataclass
class ModelConfig:
    scenario_name: str = "Профиль управления"
    duration: float = 240.0
    dt: float = 0.25
    ship_length: float = 120.0
    initial_x: float = 0.0
    initial_y: float = 0.0
    initial_speed: float = 3.2
    initial_heading_deg: float = 0.0
    max_accel: float = 0.090
    max_brake: float = 0.120
    drag_linear: float = 0.016
    drag_quadratic: float = 0.0030
    nomoto_k: float = 0.060
    nomoto_t: float = 18.0
    yaw_nonlinearity: float = 0.850
    yaw_damping: float = 0.250
    rudder_limit_deg: float = 35.0
    rudder_rate_deg: float = 3.0
    rudder_time_constant: float = 4.0
    current_speed: float = 0.35
    current_direction_deg: float = 25.0
    wind_speed: float = 6.0
    wind_direction_deg: float = 80.0
    wind_drift_coeff: float = 0.014
    use_control_profile: bool = True
    show_previous_run: bool = True
    show_vectors: bool = True
    show_reference: bool = True
    compare_to_reference: bool = True


@dataclass(order=True)
class ControlPoint:
    time: float
    throttle: float
    rudder_deg: float
    note: str = ""


@dataclass
class ReferenceTrajectory:
    x: np.ndarray
    y: np.ndarray
    t: Optional[np.ndarray] = None
    name: str = ""


@dataclass
class SimulationResult:
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    speed: np.ndarray
    heading_deg: np.ndarray
    yaw_rate_deg: np.ndarray
    throttle_cmd: np.ndarray
    rudder_cmd_deg: np.ndarray
    rudder_actual_deg: np.ndarray
    metrics: Dict[str, float | str] = field(default_factory=dict)


class ScrollableFrame(ttk.Frame):
    def __init__(self, parent: tk.Widget) -> None:
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.inner.bind("<Enter>", self._bind_mousewheel)
        self.inner.bind("<Leave>", self._unbind_mousewheel)

    def _on_inner_configure(self, _event: tk.Event) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self.window_id, width=event.width)

    def _bind_mousewheel(self, _event: tk.Event) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind_all("<Button-4>", self._on_mousewheel)
        self.canvas.bind_all("<Button-5>", self._on_mousewheel)

    def _unbind_mousewheel(self, _event: tk.Event) -> None:
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")

    def _on_mousewheel(self, event: tk.Event) -> None:
        delta = 0
        if hasattr(event, "delta") and event.delta:
            delta = int(-event.delta / 120)
        elif getattr(event, "num", None) == 4:
            delta = -1
        elif getattr(event, "num", None) == 5:
            delta = 1
        if delta:
            self.canvas.yview_scroll(delta, "units")


class ShipTrajectoryApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1600x960")
        self.minsize(1320, 780)

        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self._configure_styles()

        self.vars: Dict[str, tk.Variable] = {}
        self.result: Optional[SimulationResult] = None
        self.previous_result: Optional[SimulationResult] = None
        self.reference: Optional[ReferenceTrajectory] = None
        self.control_points: List[ControlPoint] = []
        self.animation_job: Optional[str] = None
        self.animation_index = 0

        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self._build_menu()
        self._build_layout()
        self._create_variables()
        self._build_controls()
        self._build_tabs()
        self._set_defaults(ModelConfig())
        self.load_preset_profile("Профиль управления")
        self.simulate_and_render(initial=True)

    def _configure_styles(self) -> None:
        self.configure(bg="#eef2f5")
        self.style.configure("TFrame", background="#eef2f5")
        self.style.configure("Card.TLabelframe", background="#f7f9fb")
        self.style.configure("Card.TLabelframe.Label", font=("Segoe UI", 10, "bold"))
        self.style.configure("Header.TLabel", font=("Segoe UI", 12, "bold"), background="#eef2f5")
        self.style.configure("Status.TLabel", padding=(10, 5), background="#dfe7ef")
        self.style.configure("Treeview", rowheight=24)
        self.style.configure("Accent.TButton", padding=(8, 5), font=("Segoe UI", 9, "bold"))

    def _build_menu(self) -> None:
        menubar = tk.Menu(self)

        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Новая конфигурация", command=self.reset_to_defaults)
        file_menu.add_command(label="Загрузить настройки JSON…", command=self.load_config)
        file_menu.add_command(label="Сохранить настройки JSON…", command=self.save_config)
        file_menu.add_separator()
        file_menu.add_command(label="Загрузить профиль управления CSV…", command=self.load_profile_csv)
        file_menu.add_command(label="Сохранить профиль управления CSV…", command=self.save_profile_csv)
        file_menu.add_separator()
        file_menu.add_command(label="Импорт эталонной траектории CSV…", command=self.import_reference_csv)
        file_menu.add_command(label="Экспорт результата CSV…", command=self.export_result_csv)
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.on_close)
        menubar.add_cascade(label="Файл", menu=file_menu)

        sim_menu = tk.Menu(menubar, tearoff=False)
        sim_menu.add_command(label="Рассчитать", command=self.simulate_and_render)
        sim_menu.add_command(label="Анимация", command=self.start_animation)
        sim_menu.add_command(label="Остановить анимацию", command=self.stop_animation)
        menubar.add_cascade(label="Моделирование", menu=sim_menu)

        preset_menu = tk.Menu(menubar, tearoff=False)
        for name in self.available_presets():
            preset_menu.add_command(label=name, command=lambda preset=name: self.apply_named_preset(preset))
        menubar.add_cascade(label="Шаблоны", menu=preset_menu)

        help_menu = tk.Menu(menubar, tearoff=False)
        help_menu.add_command(label="О программе", command=self.show_about)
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
        self.left_panel.configure(width=390)

        self.right_panel = ttk.Frame(container)
        self.right_panel.grid(row=0, column=1, sticky="nsew")
        self.right_panel.columnconfigure(0, weight=1)
        self.right_panel.rowconfigure(0, weight=1)

        self.status_var = tk.StringVar(value="Готово")
        self.status_label = ttk.Label(container, textvariable=self.status_var, style="Status.TLabel")
        self.status_label.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))

    def _create_variables(self) -> None:
        defaults = ModelConfig()
        for key, value in asdict(defaults).items():
            if isinstance(value, bool):
                self.vars[key] = tk.BooleanVar(value=value)
            elif isinstance(value, (float, int)):
                self.vars[key] = tk.DoubleVar(value=float(value))
            else:
                self.vars[key] = tk.StringVar(value=str(value))

        self.profile_time_var = tk.StringVar(value="0")
        self.profile_throttle_var = tk.StringVar(value="0.50")
        self.profile_rudder_var = tk.StringVar(value="0")
        self.profile_note_var = tk.StringVar(value="")

    def _build_controls(self) -> None:
        root = self.left_panel.inner
        root.columnconfigure(0, weight=1)

        ttk.Label(root, text=APP_TITLE, style="Header.TLabel").grid(
            row=0,
            column=0,
            sticky="w",
            padx=4,
            pady=(4, 10),
        )

        self._build_scenario_frame(root).grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        self._build_ship_frame(root).grid(row=2, column=0, sticky="ew", padx=4, pady=4)
        self._build_dynamics_frame(root).grid(row=3, column=0, sticky="ew", padx=4, pady=4)
        self._build_environment_frame(root).grid(row=4, column=0, sticky="ew", padx=4, pady=4)
        self._build_display_frame(root).grid(row=5, column=0, sticky="ew", padx=4, pady=4)
        self._build_actions_frame(root).grid(row=6, column=0, sticky="ew", padx=4, pady=6)
        self._build_log_frame(root).grid(row=7, column=0, sticky="nsew", padx=4, pady=4)

    def _build_tabs(self) -> None:
        self.notebook = ttk.Notebook(self.right_panel)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        self.tab_trajectory = ttk.Frame(self.notebook)
        self.tab_dynamics = ttk.Frame(self.notebook)
        self.tab_profile = ttk.Frame(self.notebook)
        self.tab_metrics = ttk.Frame(self.notebook)
        self.tab_about = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_trajectory, text="Траектория")
        self.notebook.add(self.tab_dynamics, text="Графики")
        self.notebook.add(self.tab_profile, text="Профиль управления")
        self.notebook.add(self.tab_metrics, text="Метрики и данные")
        self.notebook.add(self.tab_about, text="Справка")

        self._build_trajectory_tab()
        self._build_dynamics_tab()
        self._build_profile_tab()
        self._build_metrics_tab()
        self._build_about_tab()

    def _build_scenario_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Сценарий и расчёт", style="Card.TLabelframe", padding=10)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Шаблон профиля").grid(row=0, column=0, sticky="w", pady=2)
        self.scenario_combo = ttk.Combobox(
            frame,
            textvariable=self.vars["scenario_name"],
            values=self.available_presets(),
            state="readonly",
        )
        self.scenario_combo.grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Button(frame, text="Загрузить шаблон", command=self.apply_selected_preset).grid(
            row=0,
            column=2,
            sticky="ew",
            padx=(6, 0),
        )

        self._spin_row(frame, 1, "Длительность, с", "duration", 10.0, 5000.0, 5.0)
        self._spin_row(frame, 2, "Шаг интегрирования dt, с", "dt", 0.05, 2.0, 0.05)
        ttk.Checkbutton(
            frame,
            text="Использовать профиль управления из таблицы",
            variable=self.vars["use_control_profile"],
        ).grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 2))
        ttk.Label(
            frame,
            text="Если флажок включён, расчёт идёт по временным точкам throttle/rudder из вкладки профиля.",
            justify="left",
        ).grid(row=4, column=0, columnspan=3, sticky="w")
        return frame

    def _build_ship_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Судно и начальные условия", style="Card.TLabelframe", padding=10)
        frame.columnconfigure(1, weight=1)

        self._spin_row(frame, 0, "Длина судна, м", "ship_length", 20.0, 400.0, 1.0)
        self._spin_row(frame, 1, "Начальный X, м", "initial_x", -5000.0, 5000.0, 1.0)
        self._spin_row(frame, 2, "Начальный Y, м", "initial_y", -5000.0, 5000.0, 1.0)
        self._spin_row(frame, 3, "Начальная скорость, м/с", "initial_speed", 0.0, 25.0, 0.1)
        self._spin_row(frame, 4, "Начальный курс, °", "initial_heading_deg", -180.0, 180.0, 1.0)
        self._spin_row(frame, 5, "Макс. разгон, м/с²", "max_accel", 0.005, 1.0, 0.005)
        self._spin_row(frame, 6, "Макс. торможение, м/с²", "max_brake", 0.005, 2.0, 0.005)
        self._spin_row(frame, 7, "Линейное сопротивление", "drag_linear", 0.0, 0.3, 0.001)
        self._spin_row(frame, 8, "Квадратичное сопротивление", "drag_quadratic", 0.0, 0.1, 0.0005)
        return frame

    def _build_dynamics_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Нелинейная динамика", style="Card.TLabelframe", padding=10)
        frame.columnconfigure(1, weight=1)

        self._spin_row(frame, 0, "Nomoto K", "nomoto_k", 0.001, 0.2, 0.001)
        self._spin_row(frame, 1, "Nomoto T, с", "nomoto_t", 1.0, 120.0, 0.5)
        self._spin_row(frame, 2, "Нелинейность yaw", "yaw_nonlinearity", 0.0, 3.0, 0.05)
        self._spin_row(frame, 3, "Демпфирование yaw", "yaw_damping", 0.0, 1.5, 0.01)
        self._spin_row(frame, 4, "Лимит руля, °", "rudder_limit_deg", 5.0, 45.0, 1.0)
        self._spin_row(frame, 5, "Скорость руля, °/с", "rudder_rate_deg", 0.5, 20.0, 0.5)
        self._spin_row(frame, 6, "Постоянная рулевого привода, с", "rudder_time_constant", 0.1, 20.0, 0.5)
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

    def _build_display_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Отображение и сравнение", style="Card.TLabelframe", padding=10)
        ttk.Checkbutton(frame, text="Показывать предыдущий прогон", variable=self.vars["show_previous_run"]).grid(
            row=0,
            column=0,
            sticky="w",
        )
        ttk.Checkbutton(frame, text="Стрелки курса на траектории", variable=self.vars["show_vectors"]).grid(
            row=1,
            column=0,
            sticky="w",
        )
        ttk.Checkbutton(frame, text="Показывать эталонную траекторию", variable=self.vars["show_reference"]).grid(
            row=2,
            column=0,
            sticky="w",
        )
        ttk.Checkbutton(frame, text="Считать ошибку относительно эталона", variable=self.vars["compare_to_reference"]).grid(
            row=3,
            column=0,
            sticky="w",
        )
        ttk.Button(frame, text="Импорт эталонного CSV", command=self.import_reference_csv).grid(
            row=4,
            column=0,
            sticky="ew",
            pady=(6, 0),
        )
        return frame

    def _build_actions_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Действия", style="Card.TLabelframe", padding=10)
        frame.columnconfigure((0, 1), weight=1)

        ttk.Button(frame, text="Рассчитать", style="Accent.TButton", command=self.simulate_and_render).grid(
            row=0,
            column=0,
            sticky="ew",
            padx=2,
            pady=3,
        )
        ttk.Button(frame, text="Анимация", command=self.start_animation).grid(
            row=0,
            column=1,
            sticky="ew",
            padx=2,
            pady=3,
        )
        ttk.Button(frame, text="Сброс", command=self.reset_to_defaults).grid(
            row=1,
            column=0,
            sticky="ew",
            padx=2,
            pady=3,
        )
        ttk.Button(frame, text="Экспорт CSV", command=self.export_result_csv).grid(
            row=1,
            column=1,
            sticky="ew",
            padx=2,
            pady=3,
        )
        ttk.Button(frame, text="Сохранить JSON", command=self.save_config).grid(
            row=2,
            column=0,
            sticky="ew",
            padx=2,
            pady=3,
        )
        ttk.Button(frame, text="Загрузить JSON", command=self.load_config).grid(
            row=2,
            column=1,
            sticky="ew",
            padx=2,
            pady=3,
        )
        return frame

    def _build_log_frame(self, parent: ttk.Frame) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text="Журнал", style="Card.TLabelframe", padding=10)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(frame, height=10, wrap="word", relief="flat", bg="#fdfefe")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.log("Приложение запущено.")
        return frame

    def _build_trajectory_tab(self) -> None:
        self.tab_trajectory.columnconfigure(0, weight=1)
        self.tab_trajectory.rowconfigure(0, weight=1)

        self.fig_trajectory = Figure(figsize=(8, 6), dpi=100)
        self.ax_trajectory = self.fig_trajectory.add_subplot(111)
        self.ax_trajectory.set_title("Плановая траектория")
        self.ax_trajectory.set_xlabel("X, м")
        self.ax_trajectory.set_ylabel("Y, м")
        self.ax_trajectory.grid(True, alpha=0.35)

        self.canvas_trajectory = FigureCanvasTkAgg(self.fig_trajectory, master=self.tab_trajectory)
        self.canvas_trajectory.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.canvas_trajectory.draw()

        toolbar_frame = ttk.Frame(self.tab_trajectory)
        toolbar_frame.grid(row=1, column=0, sticky="ew")
        toolbar = NavigationToolbar2Tk(self.canvas_trajectory, toolbar_frame, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side="left", fill="x")

    def _build_dynamics_tab(self) -> None:
        self.tab_dynamics.columnconfigure(0, weight=1)
        self.tab_dynamics.rowconfigure(0, weight=1)

        self.fig_dynamics = Figure(figsize=(8, 8), dpi=100)
        self.ax_speed = self.fig_dynamics.add_subplot(411)
        self.ax_heading = self.fig_dynamics.add_subplot(412)
        self.ax_yaw = self.fig_dynamics.add_subplot(413)
        self.ax_controls = self.fig_dynamics.add_subplot(414)
        self.fig_dynamics.tight_layout(pad=1.5)

        self.canvas_dynamics = FigureCanvasTkAgg(self.fig_dynamics, master=self.tab_dynamics)
        self.canvas_dynamics.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.canvas_dynamics.draw()

    def _build_profile_tab(self) -> None:
        self.tab_profile.columnconfigure(0, weight=1)
        self.tab_profile.rowconfigure(1, weight=1)

        form = ttk.LabelFrame(self.tab_profile, text="Редактирование временных точек", padding=8)
        form.grid(row=0, column=0, sticky="ew", padx=8, pady=8)
        for col in range(8):
            form.columnconfigure(col, weight=1 if col in (1, 3, 5) else 0)

        ttk.Label(form, text="t, с").grid(row=0, column=0, sticky="w")
        ttk.Entry(form, textvariable=self.profile_time_var, width=10).grid(row=0, column=1, sticky="ew", padx=(4, 12))
        ttk.Label(form, text="Throttle [-1..1]").grid(row=0, column=2, sticky="w")
        ttk.Entry(form, textvariable=self.profile_throttle_var, width=10).grid(row=0, column=3, sticky="ew", padx=(4, 12))
        ttk.Label(form, text="Руль, °").grid(row=0, column=4, sticky="w")
        ttk.Entry(form, textvariable=self.profile_rudder_var, width=10).grid(row=0, column=5, sticky="ew", padx=(4, 12))
        ttk.Label(form, text="Примечание").grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(form, textvariable=self.profile_note_var).grid(row=1, column=1, columnspan=5, sticky="ew", pady=(8, 0))

        ttk.Button(form, text="Добавить точку", command=self.add_profile_point).grid(row=0, column=6, sticky="ew", padx=(8, 4))
        ttk.Button(form, text="Обновить выбранную", command=self.update_selected_profile_point).grid(
            row=0,
            column=7,
            sticky="ew",
        )
        ttk.Button(form, text="Удалить выбранную", command=self.delete_selected_profile_point).grid(
            row=1,
            column=6,
            sticky="ew",
            padx=(8, 4),
            pady=(8, 0),
        )
        ttk.Button(form, text="Очистить профиль", command=self.clear_profile_points).grid(
            row=1,
            column=7,
            sticky="ew",
            pady=(8, 0),
        )

        table_frame = ttk.LabelFrame(self.tab_profile, text="Таблица управляющих воздействий", padding=8)
        table_frame.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)

        columns = ("time", "throttle", "rudder", "note")
        self.profile_tree = ttk.Treeview(table_frame, columns=columns, show="headings")
        headers = {
            "time": "t, с",
            "throttle": "Throttle",
            "rudder": "Руль, °",
            "note": "Примечание",
        }
        widths = {"time": 100, "throttle": 110, "rudder": 100, "note": 420}
        for col in columns:
            self.profile_tree.heading(col, text=headers[col])
            self.profile_tree.column(col, width=widths[col], anchor="center" if col != "note" else "w")
        self.profile_tree.grid(row=0, column=0, sticky="nsew")
        self.profile_tree.bind("<<TreeviewSelect>>", self.on_profile_select)
        yscroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.profile_tree.yview)
        self.profile_tree.configure(yscrollcommand=yscroll.set)
        yscroll.grid(row=0, column=1, sticky="ns")

        btn_frame = ttk.Frame(table_frame)
        btn_frame.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(btn_frame, text="Загрузить CSV", command=self.load_profile_csv).pack(side="left", padx=(0, 4))
        ttk.Button(btn_frame, text="Сохранить CSV", command=self.save_profile_csv).pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Заполнить шаблоном", command=self.apply_selected_preset).pack(side="left", padx=4)
        ttk.Button(btn_frame, text="Пересчитать", command=self.simulate_and_render).pack(side="right")

    def _build_metrics_tab(self) -> None:
        self.tab_metrics.columnconfigure(0, weight=1)
        self.tab_metrics.columnconfigure(1, weight=1)
        self.tab_metrics.rowconfigure(1, weight=1)

        metrics_frame = ttk.LabelFrame(self.tab_metrics, text="Ключевые метрики", padding=8)
        metrics_frame.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=8)
        self.metrics_tree = ttk.Treeview(metrics_frame, columns=("name", "value"), show="headings", height=12)
        self.metrics_tree.heading("name", text="Показатель")
        self.metrics_tree.heading("value", text="Значение")
        self.metrics_tree.column("name", width=280, anchor="w")
        self.metrics_tree.column("value", width=200, anchor="e")
        self.metrics_tree.pack(fill="both", expand=True)

        summary_frame = ttk.LabelFrame(self.tab_metrics, text="Краткий отчёт", padding=8)
        summary_frame.grid(row=0, column=1, sticky="nsew", padx=(4, 8), pady=8)
        self.summary_text = tk.Text(summary_frame, height=12, wrap="word", relief="flat", bg="#fdfefe")
        self.summary_text.pack(fill="both", expand=True)

        sample_frame = ttk.LabelFrame(self.tab_metrics, text="Выборка точек траектории", padding=8)
        sample_frame.grid(row=1, column=0, columnspan=2, sticky="nsew", padx=8, pady=(0, 8))
        sample_frame.columnconfigure(0, weight=1)
        sample_frame.rowconfigure(0, weight=1)

        cols = ("t", "x", "y", "v", "psi", "r", "delta", "thr")
        self.sample_tree = ttk.Treeview(sample_frame, columns=cols, show="headings")
        headings = {
            "t": "t, с",
            "x": "X, м",
            "y": "Y, м",
            "v": "V, м/с",
            "psi": "Курс, °",
            "r": "Yaw, °/с",
            "delta": "Руль, °",
            "thr": "Throttle",
        }
        widths = {"t": 80, "x": 110, "y": 110, "v": 95, "psi": 95, "r": 95, "delta": 95, "thr": 85}
        for col in cols:
            self.sample_tree.heading(col, text=headings[col])
            self.sample_tree.column(col, width=widths[col], anchor="center")
        self.sample_tree.grid(row=0, column=0, sticky="nsew")
        yscroll = ttk.Scrollbar(sample_frame, orient="vertical", command=self.sample_tree.yview)
        self.sample_tree.configure(yscrollcommand=yscroll.set)
        yscroll.grid(row=0, column=1, sticky="ns")

    def _build_about_tab(self) -> None:
        self.tab_about.columnconfigure(0, weight=1)
        self.tab_about.rowconfigure(0, weight=1)
        text = tk.Text(self.tab_about, wrap="word", relief="flat", bg="#fdfefe", padx=16, pady=16)
        text.grid(row=0, column=0, sticky="nsew")
        note = (
            "Рабочая версия интерфейса для темы прогнозирования траектории движения судна.\n\n"
            "Что уже умеет программа:\n"
            "• изменять исходные параметры судна и среды прямо в интерфейсе;\n"
            "• редактировать профиль управления по времени: throttle и угол руля;\n"
            "• загружать/сохранять профиль управления в CSV;\n"
            "• импортировать эталонную траекторию из CSV и сравнивать расчёт с эталоном;\n"
            "• сохранять конфигурацию проекта в JSON;\n"
            "• экспортировать результат моделирования в CSV.\n\n"
            "Формат профиля управления CSV: time, throttle, rudder_deg, note\n"
            "Формат эталонной траектории CSV: x, y или t, x, y\n\n"
            "Под диплом сюда можно добавить: MMG-модель, AIS-данные, Kalman/UKF,"
            " нейросетевой прогноз и ограничения по навигационной обстановке."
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
            justify="right",
            width=12,
        )
        spin.grid(row=row, column=1, sticky="ew", pady=2)

    @staticmethod
    def available_presets() -> Sequence[str]:
        return (
            "Профиль управления",
            "Поворот с разгоном",
            "Экстренное торможение",
            "Циркуляция вправо",
            "Змейка 10/10",
            "Швартовочный манёвр",
        )

    def preset_profiles(self) -> Dict[str, List[ControlPoint]]:
        return {
            "Профиль управления": [
                ControlPoint(0.0, 0.55, 0.0, "Старт"),
                ControlPoint(40.0, 0.65, 8.0, "Плавный разгон"),
                ControlPoint(80.0, 0.60, 15.0, "Начало поворота"),
                ControlPoint(130.0, 0.45, 5.0, "Выравнивание"),
                ControlPoint(190.0, 0.30, 0.0, "Стабилизация"),
            ],
            "Поворот с разгоном": [
                ControlPoint(0.0, 0.45, 0.0, "Начало"),
                ControlPoint(25.0, 0.75, 10.0, "Разгон и перекладка"),
                ControlPoint(70.0, 0.82, 20.0, "Основной поворот"),
                ControlPoint(120.0, 0.65, 15.0, "Удержание циркуляции"),
                ControlPoint(170.0, 0.40, 0.0, "Выход"),
            ],
            "Экстренное торможение": [
                ControlPoint(0.0, 0.90, 0.0, "Разогнано"),
                ControlPoint(15.0, -1.00, 0.0, "Полное торможение"),
                ControlPoint(40.0, -0.80, 0.0, "Торможение продолжается"),
                ControlPoint(80.0, 0.00, 0.0, "Остановка"),
            ],
            "Циркуляция вправо": [
                ControlPoint(0.0, 0.60, 0.0, "Старт"),
                ControlPoint(20.0, 0.65, 25.0, "Перекладка руля"),
                ControlPoint(90.0, 0.62, 25.0, "Устойчивая циркуляция"),
                ControlPoint(180.0, 0.55, 10.0, "Снижение кривизны"),
                ControlPoint(230.0, 0.45, 0.0, "Выравнивание"),
            ],
            "Змейка 10/10": [
                ControlPoint(0.0, 0.55, 0.0, "Разгон"),
                ControlPoint(20.0, 0.60, 10.0, "Право 10"),
                ControlPoint(50.0, 0.60, -10.0, "Лево 10"),
                ControlPoint(80.0, 0.60, 10.0, "Право 10"),
                ControlPoint(110.0, 0.60, -10.0, "Лево 10"),
                ControlPoint(150.0, 0.45, 0.0, "Стабилизация"),
            ],
            "Швартовочный манёвр": [
                ControlPoint(0.0, 0.25, 0.0, "Малый ход"),
                ControlPoint(18.0, 0.20, 12.0, "Плавная перекладка"),
                ControlPoint(45.0, 0.12, 20.0, "Подвод к точке"),
                ControlPoint(75.0, -0.20, 10.0, "Подтормаживание"),
                ControlPoint(100.0, -0.35, 0.0, "Финальная остановка"),
            ],
        }

    def apply_named_preset(self, name: str) -> None:
        self.vars["scenario_name"].set(name)
        self.load_preset_profile(name)
        self.simulate_and_render()

    def apply_selected_preset(self) -> None:
        name = self.vars["scenario_name"].get()
        self.load_preset_profile(name)
        self.status_var.set(f"Загружен шаблон: {name}")
        self.log(f"Загружен шаблон профиля: {name}.")

    def load_preset_profile(self, name: str) -> None:
        presets = self.preset_profiles()
        profile = presets.get(name)
        if not profile:
            return
        self.control_points = [ControlPoint(p.time, p.throttle, p.rudder_deg, p.note) for p in profile]
        self.refresh_profile_tree()

    def _set_defaults(self, config: ModelConfig) -> None:
        for key, value in asdict(config).items():
            var = self.vars[key]
            if isinstance(var, tk.BooleanVar):
                var.set(bool(value))
            elif isinstance(var, tk.StringVar):
                var.set(str(value))
            else:
                var.set(float(value))

    def collect_config(self) -> ModelConfig:
        return ModelConfig(
            scenario_name=self.vars["scenario_name"].get(),
            duration=float(self.vars["duration"].get()),
            dt=float(self.vars["dt"].get()),
            ship_length=float(self.vars["ship_length"].get()),
            initial_x=float(self.vars["initial_x"].get()),
            initial_y=float(self.vars["initial_y"].get()),
            initial_speed=float(self.vars["initial_speed"].get()),
            initial_heading_deg=float(self.vars["initial_heading_deg"].get()),
            max_accel=float(self.vars["max_accel"].get()),
            max_brake=float(self.vars["max_brake"].get()),
            drag_linear=float(self.vars["drag_linear"].get()),
            drag_quadratic=float(self.vars["drag_quadratic"].get()),
            nomoto_k=float(self.vars["nomoto_k"].get()),
            nomoto_t=float(self.vars["nomoto_t"].get()),
            yaw_nonlinearity=float(self.vars["yaw_nonlinearity"].get()),
            yaw_damping=float(self.vars["yaw_damping"].get()),
            rudder_limit_deg=float(self.vars["rudder_limit_deg"].get()),
            rudder_rate_deg=float(self.vars["rudder_rate_deg"].get()),
            rudder_time_constant=float(self.vars["rudder_time_constant"].get()),
            current_speed=float(self.vars["current_speed"].get()),
            current_direction_deg=float(self.vars["current_direction_deg"].get()),
            wind_speed=float(self.vars["wind_speed"].get()),
            wind_direction_deg=float(self.vars["wind_direction_deg"].get()),
            wind_drift_coeff=float(self.vars["wind_drift_coeff"].get()),
            use_control_profile=bool(self.vars["use_control_profile"].get()),
            show_previous_run=bool(self.vars["show_previous_run"].get()),
            show_vectors=bool(self.vars["show_vectors"].get()),
            show_reference=bool(self.vars["show_reference"].get()),
            compare_to_reference=bool(self.vars["compare_to_reference"].get()),
        )

    def validate_config(self, config: ModelConfig) -> None:
        if config.dt <= 0.0:
            raise ValueError("Шаг интегрирования dt должен быть больше нуля.")
        if config.duration <= config.dt:
            raise ValueError("Длительность расчёта должна быть больше dt.")
        if config.nomoto_t <= 0.0:
            raise ValueError("Постоянная времени T должна быть больше нуля.")
        if config.rudder_time_constant <= 0.0:
            raise ValueError("Постоянная привода руля должна быть больше нуля.")
        if config.ship_length <= 0.0:
            raise ValueError("Длина судна должна быть больше нуля.")

    def add_profile_point(self) -> None:
        try:
            point = self.read_profile_form()
        except ValueError as exc:
            messagebox.showerror("Ошибка ввода", str(exc))
            return
        self.control_points.append(point)
        self.control_points.sort()
        self.refresh_profile_tree(select_time=point.time)
        self.log(f"Добавлена точка профиля: t={point.time:.2f}, throttle={point.throttle:.2f}, rudder={point.rudder_deg:.1f}°")

    def update_selected_profile_point(self) -> None:
        selected = self.profile_tree.selection()
        if not selected:
            messagebox.showinfo("Профиль управления", "Сначала выберите строку в таблице.")
            return
        try:
            point = self.read_profile_form()
        except ValueError as exc:
            messagebox.showerror("Ошибка ввода", str(exc))
            return
        index = int(selected[0])
        self.control_points[index] = point
        self.control_points.sort()
        self.refresh_profile_tree(select_time=point.time)
        self.log(f"Точка профиля обновлена: t={point.time:.2f}")

    def delete_selected_profile_point(self) -> None:
        selected = self.profile_tree.selection()
        if not selected:
            return
        index = int(selected[0])
        point = self.control_points.pop(index)
        self.refresh_profile_tree()
        self.log(f"Точка профиля удалена: t={point.time:.2f}")

    def clear_profile_points(self) -> None:
        if not self.control_points:
            return
        if not messagebox.askyesno("Очистка", "Удалить все точки профиля?"):
            return
        self.control_points.clear()
        self.refresh_profile_tree()
        self.log("Профиль управления очищен.")

    def read_profile_form(self) -> ControlPoint:
        time = float(self.profile_time_var.get().replace(",", "."))
        throttle = float(self.profile_throttle_var.get().replace(",", "."))
        rudder_deg = float(self.profile_rudder_var.get().replace(",", "."))
        note = self.profile_note_var.get().strip()
        if time < 0.0:
            raise ValueError("Время точки должно быть неотрицательным.")
        if throttle < -1.0 or throttle > 1.0:
            raise ValueError("Throttle должен быть в диапазоне [-1; 1].")
        return ControlPoint(time=time, throttle=throttle, rudder_deg=rudder_deg, note=note)

    def on_profile_select(self, _event: tk.Event) -> None:
        selected = self.profile_tree.selection()
        if not selected:
            return
        idx = int(selected[0])
        point = self.control_points[idx]
        self.profile_time_var.set(f"{point.time:.2f}")
        self.profile_throttle_var.set(f"{point.throttle:.2f}")
        self.profile_rudder_var.set(f"{point.rudder_deg:.2f}")
        self.profile_note_var.set(point.note)

    def refresh_profile_tree(self, select_time: Optional[float] = None) -> None:
        self.control_points.sort()
        self.profile_tree.delete(*self.profile_tree.get_children())
        selected_id: Optional[str] = None
        for idx, point in enumerate(self.control_points):
            iid = str(idx)
            self.profile_tree.insert(
                "",
                "end",
                iid=iid,
                values=(
                    f"{point.time:.2f}",
                    f"{point.throttle:.2f}",
                    f"{point.rudder_deg:.2f}",
                    point.note,
                ),
            )
            if select_time is not None and abs(point.time - select_time) < 1e-9:
                selected_id = iid
        if selected_id is not None:
            self.profile_tree.selection_set(selected_id)
            self.profile_tree.focus(selected_id)

    def get_commands(self, t: np.ndarray, config: ModelConfig) -> tuple[np.ndarray, np.ndarray]:
        if config.use_control_profile and self.control_points:
            times = np.array([p.time for p in self.control_points], dtype=float)
            throttle = np.array([p.throttle for p in self.control_points], dtype=float)
            rudder = np.array([p.rudder_deg for p in self.control_points], dtype=float)
            throttle_cmd = np.interp(t, times, throttle, left=throttle[0], right=throttle[-1])
            rudder_cmd = np.interp(t, times, rudder, left=rudder[0], right=rudder[-1])
            return throttle_cmd, rudder_cmd

        presets = self.preset_profiles().get(config.scenario_name) or self.preset_profiles()["Профиль управления"]
        times = np.array([p.time for p in presets], dtype=float)
        throttle = np.array([p.throttle for p in presets], dtype=float)
        rudder = np.array([p.rudder_deg for p in presets], dtype=float)
        throttle_cmd = np.interp(t, times, throttle, left=throttle[0], right=throttle[-1])
        rudder_cmd = np.interp(t, times, rudder, left=rudder[0], right=rudder[-1])
        return throttle_cmd, rudder_cmd

    def simulate(self, config: ModelConfig) -> SimulationResult:
        self.validate_config(config)
        t = np.arange(0.0, config.duration + config.dt, config.dt)
        n = len(t)

        x = np.zeros(n, dtype=float)
        y = np.zeros(n, dtype=float)
        speed = np.zeros(n, dtype=float)
        heading = np.zeros(n, dtype=float)
        yaw_rate = np.zeros(n, dtype=float)
        rudder_actual = np.zeros(n, dtype=float)

        x[0] = config.initial_x
        y[0] = config.initial_y
        speed[0] = max(0.0, config.initial_speed)
        heading[0] = math.radians(config.initial_heading_deg)

        throttle_cmd, rudder_cmd = self.get_commands(t, config)

        current_angle = math.radians(config.current_direction_deg)
        wind_angle = math.radians(config.wind_direction_deg)
        current_vec = np.array([
            config.current_speed * math.cos(current_angle),
            config.current_speed * math.sin(current_angle),
        ])
        wind_vec = np.array([
            config.wind_speed * math.cos(wind_angle),
            config.wind_speed * math.sin(wind_angle),
        ])

        for i in range(n - 1):
            cmd_delta = float(np.clip(rudder_cmd[i], -config.rudder_limit_deg, config.rudder_limit_deg))
            delta_error = cmd_delta - rudder_actual[i]
            desired_rate = delta_error / config.rudder_time_constant
            limited_rate = float(
                np.clip(desired_rate, -config.rudder_rate_deg, config.rudder_rate_deg)
            )
            rudder_actual[i + 1] = float(
                np.clip(
                    rudder_actual[i] + limited_rate * config.dt,
                    -config.rudder_limit_deg,
                    config.rudder_limit_deg,
                )
            )

            thrust_acc = config.max_accel * max(throttle_cmd[i], 0.0)
            brake_acc = config.max_brake * max(-throttle_cmd[i], 0.0)
            drag = config.drag_linear * speed[i] + config.drag_quadratic * speed[i] * abs(speed[i])
            accel = thrust_acc - brake_acc - drag
            speed[i + 1] = max(0.0, speed[i] + accel * config.dt)

            delta_rad = math.radians(rudder_actual[i])
            speed_gain = 0.35 + 0.65 * (1.0 - math.exp(-0.30 * max(speed[i], 0.0)))
            nonlinear = config.yaw_nonlinearity * abs(yaw_rate[i]) * yaw_rate[i]
            yaw_damping = config.yaw_damping * yaw_rate[i]
            yaw_dot = (
                config.nomoto_k * delta_rad * speed_gain
                - yaw_rate[i]
                - yaw_damping
                - nonlinear
            ) / config.nomoto_t
            yaw_rate[i + 1] = yaw_rate[i] + yaw_dot * config.dt
            heading[i + 1] = heading[i] + yaw_rate[i + 1] * config.dt

            body_vec = np.array([
                speed[i] * math.cos(heading[i]),
                speed[i] * math.sin(heading[i]),
            ])
            drift_vec = current_vec + config.wind_drift_coeff * wind_vec
            total_vec = body_vec + drift_vec
            x[i + 1] = x[i] + total_vec[0] * config.dt
            y[i + 1] = y[i] + total_vec[1] * config.dt

        heading_deg = np.degrees(heading)
        yaw_rate_deg = np.degrees(yaw_rate)
        metrics = self.compute_metrics(
            config,
            t,
            x,
            y,
            speed,
            heading_deg,
            yaw_rate_deg,
            throttle_cmd,
            rudder_cmd,
            rudder_actual,
        )
        return SimulationResult(
            t=t,
            x=x,
            y=y,
            speed=speed,
            heading_deg=heading_deg,
            yaw_rate_deg=yaw_rate_deg,
            throttle_cmd=throttle_cmd,
            rudder_cmd_deg=rudder_cmd,
            rudder_actual_deg=rudder_actual,
            metrics=metrics,
        )

    def compute_metrics(
        self,
        config: ModelConfig,
        t: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        speed: np.ndarray,
        heading_deg: np.ndarray,
        yaw_rate_deg: np.ndarray,
        throttle_cmd: np.ndarray,
        rudder_cmd_deg: np.ndarray,
        rudder_actual_deg: np.ndarray,
    ) -> Dict[str, float | str]:
        step_lengths = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
        path_length = float(step_lengths.sum())
        displacement = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
        max_speed = float(np.max(speed))
        mean_speed = float(np.mean(speed))
        max_abs_rudder = float(np.max(np.abs(rudder_actual_deg)))
        max_abs_yaw = float(np.max(np.abs(yaw_rate_deg)))
        heading_change = float(heading_deg[-1] - heading_deg[0])

        nonzero = np.where(np.abs(np.radians(yaw_rate_deg)) > 1e-4)[0]
        turning_radius = float(np.mean(speed[nonzero] / np.abs(np.radians(yaw_rate_deg[nonzero])))) if len(nonzero) else float("nan")

        stopping_distance = float("nan")
        negative = np.where(throttle_cmd < -0.01)[0]
        if len(negative):
            start_idx = int(negative[0])
            stopped = np.where(speed[start_idx:] < 0.15)[0]
            if len(stopped):
                stop_idx = start_idx + int(stopped[0])
                stopping_distance = float(np.sum(step_lengths[start_idx:stop_idx]))

        metrics: Dict[str, float | str] = {
            "Длительность расчёта, с": float(config.duration),
            "Шаг dt, с": float(config.dt),
            "Длина пути, м": path_length,
            "Смещение от старта, м": displacement,
            "Максимальная скорость, м/с": max_speed,
            "Средняя скорость, м/с": mean_speed,
            "Финальный курс, °": float(heading_deg[-1]),
            "Изменение курса, °": heading_change,
            "Максимальная угловая скорость, °/с": max_abs_yaw,
            "Максимальная фактическая перекладка руля, °": max_abs_rudder,
            "Оценка радиуса циркуляции, м": turning_radius,
            "Оценка тормозного пути, м": stopping_distance,
        }

        if self.reference is not None and config.compare_to_reference:
            ref = self.reference
            if ref.t is not None and len(ref.t) > 1:
                ref_x = np.interp(t, ref.t, ref.x)
                ref_y = np.interp(t, ref.t, ref.y)
            else:
                target_idx = np.linspace(0, len(x) - 1, num=len(ref.x))
                sim_idx = np.arange(len(x))
                ref_x = np.interp(sim_idx, target_idx, ref.x)
                ref_y = np.interp(sim_idx, target_idx, ref.y)
            min_len = min(len(x), len(ref_x))
            err = np.sqrt((x[:min_len] - ref_x[:min_len]) ** 2 + (y[:min_len] - ref_y[:min_len]) ** 2)
            metrics["Средняя ошибка относительно эталона, м"] = float(np.mean(err))
            metrics["Максимальная ошибка относительно эталона, м"] = float(np.max(err))
        return metrics

    def simulate_and_render(self, initial: bool = False) -> None:
        self.stop_animation()
        try:
            config = self.collect_config()
            new_result = self.simulate(config)
        except Exception as exc:
            messagebox.showerror("Ошибка расчёта", str(exc))
            self.status_var.set(f"Ошибка: {exc}")
            return

        if self.result is not None and config.show_previous_run:
            self.previous_result = self.result
        elif not config.show_previous_run:
            self.previous_result = None
        self.result = new_result

        self.render_all(config)
        self.status_var.set("Расчёт завершён")
        if not initial:
            self.log("Расчёт выполнен успешно.")

    def render_all(self, config: ModelConfig) -> None:
        if self.result is None:
            return
        self.render_trajectory(config)
        self.render_dynamics()
        self.render_metrics()
        self.render_samples()
        self.render_summary(config)

    def render_trajectory(self, config: ModelConfig) -> None:
        if self.result is None:
            return
        r = self.result
        self.ax_trajectory.clear()
        self.ax_trajectory.set_title("Плановая траектория")
        self.ax_trajectory.set_xlabel("X, м")
        self.ax_trajectory.set_ylabel("Y, м")
        self.ax_trajectory.grid(True, alpha=0.35)

        if self.previous_result is not None and config.show_previous_run:
            self.ax_trajectory.plot(
                self.previous_result.x,
                self.previous_result.y,
                linestyle="--",
                linewidth=1.4,
                alpha=0.7,
                label="Предыдущий прогон",
            )

        if self.reference is not None and config.show_reference:
            label = f"Эталон: {self.reference.name}" if self.reference.name else "Эталонная траектория"
            self.ax_trajectory.plot(self.reference.x, self.reference.y, linewidth=1.8, alpha=0.8, label=label)

        self.ax_trajectory.plot(r.x, r.y, linewidth=2.3, label="Текущий прогон")
        self.ax_trajectory.scatter([r.x[0]], [r.y[0]], s=40, label="Старт")
        self.ax_trajectory.scatter([r.x[-1]], [r.y[-1]], s=50, marker="x", label="Финиш")

        if config.show_vectors:
            stride = max(1, len(r.t) // 18)
            idx = np.arange(0, len(r.t), stride)
            u = np.cos(np.radians(r.heading_deg[idx]))
            v = np.sin(np.radians(r.heading_deg[idx]))
            self.ax_trajectory.quiver(r.x[idx], r.y[idx], u, v, angles="xy", scale_units="xy", scale=0.03)

        self.ax_trajectory.axis("equal")
        self.ax_trajectory.legend(loc="best")
        self.fig_trajectory.tight_layout()
        self.canvas_trajectory.draw_idle()

    def render_dynamics(self) -> None:
        if self.result is None:
            return
        r = self.result
        axes = [self.ax_speed, self.ax_heading, self.ax_yaw, self.ax_controls]
        for ax in axes:
            ax.clear()
            ax.grid(True, alpha=0.3)

        self.ax_speed.plot(r.t, r.speed)
        self.ax_speed.set_ylabel("V, м/с")
        self.ax_speed.set_title("Скорость")

        self.ax_heading.plot(r.t, r.heading_deg)
        self.ax_heading.set_ylabel("Курс, °")
        self.ax_heading.set_title("Курс")

        self.ax_yaw.plot(r.t, r.yaw_rate_deg)
        self.ax_yaw.set_ylabel("Yaw, °/с")
        self.ax_yaw.set_title("Угловая скорость")

        self.ax_controls.plot(r.t, r.throttle_cmd, label="Throttle")
        self.ax_controls.plot(r.t, r.rudder_cmd_deg, label="Команда руля")
        self.ax_controls.plot(r.t, r.rudder_actual_deg, linestyle="--", label="Факт. руль")
        self.ax_controls.set_ylabel("Управление")
        self.ax_controls.set_xlabel("Время, с")
        self.ax_controls.set_title("Команды управления")
        self.ax_controls.legend(loc="best")

        self.fig_dynamics.tight_layout(pad=1.5)
        self.canvas_dynamics.draw_idle()

    def render_metrics(self) -> None:
        if self.result is None:
            return
        self.metrics_tree.delete(*self.metrics_tree.get_children())
        for name, value in self.result.metrics.items():
            self.metrics_tree.insert("", "end", values=(name, self._fmt_metric(value)))

    def render_samples(self) -> None:
        if self.result is None:
            return
        r = self.result
        self.sample_tree.delete(*self.sample_tree.get_children())
        stride = max(1, len(r.t) // 180)
        for i in range(0, len(r.t), stride):
            self.sample_tree.insert(
                "",
                "end",
                values=(
                    f"{r.t[i]:.1f}",
                    f"{r.x[i]:.2f}",
                    f"{r.y[i]:.2f}",
                    f"{r.speed[i]:.2f}",
                    f"{r.heading_deg[i]:.2f}",
                    f"{r.yaw_rate_deg[i]:.3f}",
                    f"{r.rudder_actual_deg[i]:.2f}",
                    f"{r.throttle_cmd[i]:.2f}",
                ),
            )

    def render_summary(self, config: ModelConfig) -> None:
        if self.result is None:
            return
        text = (
            f"Сценарий: {config.scenario_name}\n"
            f"Точек в профиле управления: {len(self.control_points)}\n"
            f"Длительность: {config.duration:.1f} с\n"
            f"Шаг интегрирования: {config.dt:.2f} с\n"
            f"Начальная скорость: {config.initial_speed:.2f} м/с\n"
            f"Течение: {config.current_speed:.2f} м/с, {config.current_direction_deg:.1f}°\n"
            f"Ветер: {config.wind_speed:.2f} м/с, {config.wind_direction_deg:.1f}°\n"
        )
        if self.reference is not None:
            text += f"Эталон: {self.reference.name or 'загружен'}\n"
        self.summary_text.delete("1.0", "end")
        self.summary_text.insert("1.0", text)

    def start_animation(self) -> None:
        if self.result is None:
            return
        self.stop_animation()
        self.animation_index = 2
        self.status_var.set("Идёт анимация траектории")
        self._animate_step()

    def _animate_step(self) -> None:
        if self.result is None:
            return
        total = len(self.result.t)
        idx = min(self.animation_index, total)
        self.ax_trajectory.clear()
        self.ax_trajectory.set_title("Анимация траектории")
        self.ax_trajectory.set_xlabel("X, м")
        self.ax_trajectory.set_ylabel("Y, м")
        self.ax_trajectory.grid(True, alpha=0.35)

        if self.reference is not None and self.vars["show_reference"].get():
            self.ax_trajectory.plot(self.reference.x, self.reference.y, alpha=0.7, label="Эталон")

        self.ax_trajectory.plot(self.result.x[:idx], self.result.y[:idx], linewidth=2.2, label="Текущий прогон")
        self.ax_trajectory.scatter([self.result.x[0]], [self.result.y[0]], s=40, label="Старт")
        self.ax_trajectory.scatter([self.result.x[idx - 1]], [self.result.y[idx - 1]], s=50, marker="o", label="Судно")
        self.ax_trajectory.axis("equal")
        self.ax_trajectory.legend(loc="best")
        self.canvas_trajectory.draw_idle()

        if idx < total:
            self.animation_index += max(1, total // 160)
            self.animation_job = self.after(35, self._animate_step)
        else:
            self.animation_job = None
            self.status_var.set("Анимация завершена")

    def stop_animation(self) -> None:
        if self.animation_job is not None:
            self.after_cancel(self.animation_job)
            self.animation_job = None
        if self.result is not None:
            self.render_trajectory(self.collect_config())

    def save_config(self) -> None:
        config = self.collect_config()
        path = filedialog.asksaveasfilename(
            title="Сохранить настройки",
            defaultextension=".json",
            initialfile=DEFAULT_CONFIG_NAME,
            filetypes=[("JSON", "*.json")],
        )
        if not path:
            return
        payload = {
            "config": asdict(config),
            "control_profile": [asdict(point) for point in self.control_points],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.status_var.set("Настройки сохранены")
        self.log(f"Конфигурация сохранена: {path}")

    def load_config(self) -> None:
        path = filedialog.askopenfilename(
            title="Загрузить настройки",
            filetypes=[("JSON", "*.json"), ("Все файлы", "*.*")],
        )
        if not path:
            return
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = payload.get("config", payload)
        self._set_defaults(ModelConfig(**cfg))
        profile_raw = payload.get("control_profile", [])
        self.control_points = [ControlPoint(**row) for row in profile_raw]
        self.refresh_profile_tree()
        self.simulate_and_render()
        self.log(f"Конфигурация загружена: {path}")

    def export_result_csv(self) -> None:
        if self.result is None:
            messagebox.showinfo("Экспорт", "Сначала выполните расчёт.")
            return
        path = filedialog.asksaveasfilename(
            title="Экспорт результата",
            defaultextension=".csv",
            initialfile=DEFAULT_RESULT_NAME,
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "t",
                    "x",
                    "y",
                    "speed",
                    "heading_deg",
                    "yaw_rate_deg",
                    "throttle_cmd",
                    "rudder_cmd_deg",
                    "rudder_actual_deg",
                ]
            )
            for i in range(len(self.result.t)):
                writer.writerow(
                    [
                        self.result.t[i],
                        self.result.x[i],
                        self.result.y[i],
                        self.result.speed[i],
                        self.result.heading_deg[i],
                        self.result.yaw_rate_deg[i],
                        self.result.throttle_cmd[i],
                        self.result.rudder_cmd_deg[i],
                        self.result.rudder_actual_deg[i],
                    ]
                )
        self.status_var.set("Результат экспортирован")
        self.log(f"Результат сохранён в CSV: {path}")

    def save_profile_csv(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Сохранить профиль управления",
            defaultextension=".csv",
            initialfile=DEFAULT_PROFILE_NAME,
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time", "throttle", "rudder_deg", "note"])
            for point in self.control_points:
                writer.writerow([point.time, point.throttle, point.rudder_deg, point.note])
        self.status_var.set("Профиль управления сохранён")
        self.log(f"Профиль управления сохранён: {path}")

    def load_profile_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Загрузить профиль управления",
            filetypes=[("CSV", "*.csv"), ("Все файлы", "*.*")],
        )
        if not path:
            return
        profile: List[ControlPoint] = []
        with open(path, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                profile.append(
                    ControlPoint(
                        time=float(row["time"]),
                        throttle=float(row["throttle"]),
                        rudder_deg=float(row["rudder_deg"]),
                        note=row.get("note", ""),
                    )
                )
        self.control_points = sorted(profile)
        self.vars["use_control_profile"].set(True)
        self.refresh_profile_tree()
        self.simulate_and_render()
        self.log(f"Профиль управления загружен: {path}")

    def import_reference_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Импорт эталонной траектории",
            filetypes=[("CSV", "*.csv"), ("Все файлы", "*.*")],
        )
        if not path:
            return
        with open(path, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            lower = {name.lower(): name for name in fieldnames}
            if "x" not in lower or "y" not in lower:
                raise ValueError("В эталонном CSV обязательны столбцы x и y. Допустим также столбец t.")
            xs: List[float] = []
            ys: List[float] = []
            ts: List[float] = []
            has_t = "t" in lower
            for row in reader:
                xs.append(float(row[lower["x"]]))
                ys.append(float(row[lower["y"]]))
                if has_t:
                    ts.append(float(row[lower["t"]]))
        ref_t = np.array(ts, dtype=float) if ts else None
        self.reference = ReferenceTrajectory(
            x=np.array(xs, dtype=float),
            y=np.array(ys, dtype=float),
            t=ref_t,
            name=Path(path).name,
        )
        self.status_var.set("Эталонная траектория загружена")
        self.log(f"Импортирована эталонная траектория: {path}")
        if self.result is not None:
            self.simulate_and_render()

    def reset_to_defaults(self) -> None:
        self.stop_animation()
        self._set_defaults(ModelConfig())
        self.load_preset_profile("Профиль управления")
        self.reference = None
        self.previous_result = None
        self.simulate_and_render()
        self.log("Параметры сброшены к значениям по умолчанию.")

    @staticmethod
    def _fmt_metric(value: float | str) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, (float, int)):
            if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                return "—"
            return f"{value:,.3f}".replace(",", " ")
        return str(value)

    def show_about(self) -> None:
        messagebox.showinfo(
            "О программе",
            "Рабочая версия интерфейса для моделирования траектории судна.\n"
            "Можно менять параметры модели, редактировать профиль управления,\n"
            "импортировать эталонные данные и экспортировать результаты.",
        )

    def log(self, text: str) -> None:
        self.log_text.insert("end", text + "\n")
        self.log_text.see("end")

    def on_close(self) -> None:
        self.stop_animation()
        self.destroy()


def main() -> None:
    app = ShipTrajectoryApp()
    app.mainloop()


if __name__ == "__main__":
    main()
