"""
基于 CNN 的花卉识别可视化窗口

功能：
    - 选择 .keras 模型文件
    - 选择待分类图片
    - 预览图片并显示预测结果
    - 支持持续预测（模型加载一次，可连续预测多张图片）

运行方式：
    python flower_gui.py
"""

from __future__ import annotations

import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import tensorflow as tf
from PIL import Image, ImageTk

from flower_cnn import predict_single_image, IMG_SIZE

# ----------------------------- 配色方案 -----------------------------
BG_COLOR = "#F5F7FA"          # 主背景色
CARD_BG = "#FFFFFF"           # 卡片背景
PRIMARY = "#2563EB"           # 主色调（蓝色）
PRIMARY_HOVER = "#1D4ED8"     # 主色调悬停
SUCCESS = "#059669"           # 成功/预测结果色
WARNING = "#D97706"           # 警告色
TEXT_PRIMARY = "#1F2937"      # 主文字
TEXT_SECONDARY = "#6B7280"    # 次要文字
BORDER = "#E5E7EB"            # 边框色


class FlowerClassifierGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("🌸 花卉智能识别系统")
        self.root.geometry("1000x1000")
        self.root.configure(bg=BG_COLOR)
        self.root.resizable(False, False)

        # 自定义字体
        self.font_title = ("Microsoft YaHei", 18, "bold")
        self.font_section = ("Microsoft YaHei", 11, "bold")
        self.font_body = ("Microsoft YaHei", 10)
        self.font_result = ("Microsoft YaHei", 16, "bold")
        self.font_confidence = ("Microsoft YaHei", 13)

        self.model: tf.keras.Model | None = None
        self.model_path: Path | None = None
        self.image_path: Path | None = None
        self.class_names: list[str] = []
        self.photo = None

        self._build_ui()

    # ----------------------------- UI 构建 -----------------------------
    def _build_ui(self) -> None:
        # 标题
        title = tk.Label(
            self.root,
            text="🌸 花卉智能识别系统",
            font=self.font_title,
            fg=PRIMARY,
            bg=BG_COLOR,
        )
        title.pack(pady=(20, 5))

        subtitle = tk.Label(
            self.root,
            text="基于卷积神经网络（CNN）的 Flowers-5 分类器",
            font=("Microsoft YaHei", 10),
            fg=TEXT_SECONDARY,
            bg=BG_COLOR,
        )
        subtitle.pack(pady=(0, 15))

        # 主内容区
        content = tk.Frame(self.root, bg=BG_COLOR)
        content.pack(fill="both", expand=True, padx=25, pady=5)

        # ---------- 模型选择卡片 ----------
        model_card = self._create_card(content, "🧠 模型配置")
        model_card.pack(fill="x", pady=5)

        model_row = tk.Frame(model_card, bg=CARD_BG)
        model_row.pack(fill="x", pady=5)

        self.model_status = tk.Label(
            model_row,
            text="❌ 未加载模型",
            font=self.font_body,
            fg=WARNING,
            bg=CARD_BG,
            anchor="w",
        )
        self.model_status.pack(side="left", fill="x", expand=True)

        self.btn_load_model = self._create_button(
            model_row, "📂 选择模型", self._select_model, PRIMARY
        )
        self.btn_load_model.pack(side="right", padx=(10, 0))

        # 类别名称
        class_row = tk.Frame(model_card, bg=CARD_BG)
        class_row.pack(fill="x", pady=(8, 0))

        tk.Label(class_row, text="类别：", font=self.font_body, bg=CARD_BG, fg=TEXT_PRIMARY).pack(side="left")

        self.class_var = tk.StringVar(value="daisy, dandelion, roses, sunflowers, tulips")
        self.class_entry = tk.Entry(
            class_row,
            textvariable=self.class_var,
            font=self.font_body,
            bg="#F9FAFB",
            fg=TEXT_PRIMARY,
            relief="solid",
            bd=1,
            highlightbackground=BORDER,
        )
        self.class_entry.pack(side="left", fill="x", expand=True, padx=(5, 0))

        # ---------- 图片选择卡片 ----------
        img_card = self._create_card(content, "🖼️ 图片选择")
        img_card.pack(fill="x", pady=5)

        img_row = tk.Frame(img_card, bg=CARD_BG)
        img_row.pack(fill="x", pady=5)

        self.img_status = tk.Label(
            img_row,
            text="❌ 未选择图片",
            font=self.font_body,
            fg=WARNING,
            bg=CARD_BG,
            anchor="w",
        )
        self.img_status.pack(side="left", fill="x", expand=True)

        self.btn_load_img = self._create_button(
            img_row, "📂 选择图片", self._select_image, PRIMARY
        )
        self.btn_load_img.pack(side="right", padx=(10, 0))

        # ---------- 图片预览卡片 ----------
        preview_card = self._create_card(content, "👁️ 图片预览")
        preview_card.pack(fill="x", pady=5)

        self.preview_container = tk.Frame(preview_card, bg=CARD_BG, width=300, height=300)
        self.preview_container.pack(pady=10)
        self.preview_container.pack_propagate(False)

        self.preview_label = tk.Label(
            self.preview_container,
            text="请选择一张花卉图片",
            font=("Microsoft YaHei", 12),
            fg=TEXT_SECONDARY,
            bg=CARD_BG,
        )
        self.preview_label.place(relx=0.5, rely=0.5, anchor="center")

        # ---------- 预测结果卡片 ----------
        result_card = self._create_card(content, "📊 预测结果")
        result_card.pack(fill="x", pady=5)

        self.result_main = tk.Label(
            result_card,
            text="等待预测...",
            font=self.font_result,
            fg=TEXT_SECONDARY,
            bg=CARD_BG,
        )
        self.result_main.pack(pady=(10, 5))

        self.result_detail = tk.Label(
            result_card,
            text="",
            font=self.font_confidence,
            fg=TEXT_SECONDARY,
            bg=CARD_BG,
        )
        self.result_detail.pack(pady=(0, 10))

        # ---------- 操作按钮区 ----------
        btn_container = tk.Frame(self.root, bg=BG_COLOR)
        btn_container.pack(fill="x", padx=25, pady=(5, 20))

        self.btn_predict = self._create_button(
            btn_container, "🔍 开始预测", self._predict, SUCCESS, width=20
        )
        self.btn_predict.pack(fill="x", pady=(0, 8))
        self.btn_predict.config(state="disabled")

        self.btn_continue = self._create_button(
            btn_container, "🔄 继续预测（选下一张）", self._continue_predict, "#7C3AED", width=20
        )
        self.btn_continue.pack(fill="x", pady=(0, 8))
        self.btn_continue.config(state="disabled")

        self._create_button(
            btn_container, "❌ 退出程序", self.root.quit, "#DC2626", width=20
        ).pack(fill="x")

    # ----------------------------- 辅助方法 -----------------------------
    def _create_card(self, parent: tk.Widget, title: str) -> tk.Frame:
        """创建带标题的卡片容器。"""
        card = tk.Frame(parent, bg=CARD_BG, bd=0)
        # 模拟圆角和阴影（用内边距 + 边框）
        card.configure(highlightbackground=BORDER, highlightthickness=1)

        header = tk.Label(
            card,
            text=title,
            font=self.font_section,
            fg=TEXT_PRIMARY,
            bg=CARD_BG,
            anchor="w",
        )
        header.pack(fill="x", padx=15, pady=(12, 0))

        sep = tk.Frame(card, height=1, bg=BORDER)
        sep.pack(fill="x", padx=15, pady=(8, 0))

        return card

    def _create_button(
        self,
        parent: tk.Widget,
        text: str,
        command,
        bg_color: str,
        width: int = 12,
    ) -> tk.Button:
        """创建统一样式的按钮。"""
        btn = tk.Button(
            parent,
            text=text,
            font=self.font_body,
            bg=bg_color,
            fg="white",
            activebackground=bg_color,
            activeforeground="white",
            disabledforeground="#A0A0A0",
            relief="flat",
            bd=0,
            padx=15,
            pady=8,
            cursor="hand2",
            command=command,
            width=width,
        )

        # 悬停效果
        def on_enter(_):
            if btn["state"] == "normal":
                btn["bg"] = self._darken(bg_color)

        def on_leave(_):
            btn["bg"] = bg_color

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        return btn

    @staticmethod
    def _darken(hex_color: str) -> str:
        """将颜色稍微加深，用于悬停效果。"""
        hex_color = hex_color.lstrip("#")
        r = max(0, int(hex_color[0:2], 16) - 20)
        g = max(0, int(hex_color[2:4], 16) - 20)
        b = max(0, int(hex_color[4:6], 16) - 20)
        return f"#{r:02x}{g:02x}{b:02x}"

    # ----------------------------- 事件处理 -----------------------------
    def _select_model(self) -> None:
        path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[("Keras 模型", "*.keras"), ("所有文件", "*.*")],
            initialdir=str(Path("./outputs").resolve()) if Path("./outputs").exists() else ".",
        )
        if not path:
            return

        self.model_path = Path(path)
        self.model_status.config(text=f"📁 {self.model_path.name}", fg=TEXT_PRIMARY)

        # 自动加载类别名称
        json_path = self.model_path.parent / "class_names.json"
        if json_path.exists():
            try:
                self.class_names = json.loads(json_path.read_text(encoding="utf-8"))
                self.class_var.set(", ".join(self.class_names))
            except Exception:
                pass

        # 加载模型
        try:
            self.model = tf.keras.models.load_model(str(self.model_path))
            self._warmup_model()
            self.model_status.config(text=f"✅ 模型已加载：{self.model_path.name}", fg=SUCCESS)
            messagebox.showinfo("成功", "模型加载成功！")
        except Exception as e:
            messagebox.showerror("错误", f"模型加载失败：{e}")
            self.model = None
            self.model_status.config(text="❌ 模型加载失败", fg="#DC2626")

        self._update_buttons()

    def _select_image(self) -> None:
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("所有文件", "*.*"),
            ],
        )
        if not path:
            return

        self.image_path = Path(path)
        self.img_status.config(text=f"📁 {self.image_path.name}", fg=TEXT_PRIMARY)
        self._show_preview(self.image_path)
        self._update_buttons()

    def _show_preview(self, path: Path) -> None:
        try:
            img = Image.open(path)
            # 等比缩放，适应 300x300 容器
            img.thumbnail((280, 280), Image.LANCZOS)
            self.photo = ImageTk.PhotoImage(img)
            self.preview_label.config(image=self.photo, text="")
            self.preview_label.place(relx=0.5, rely=0.5, anchor="center")
        except Exception as e:
            messagebox.showerror("错误", f"无法加载图片：{e}")

    def _warmup_model(self) -> None:
        """用虚拟图片预热模型，避免首次预测延迟。"""
        try:
            dummy = tf.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=tf.float32)
            _ = self.model.predict(dummy, verbose=0)
        except Exception:
            pass

    def _update_buttons(self) -> None:
        ready = self.model is not None and self.image_path is not None
        self.btn_predict.config(state="normal" if ready else "disabled")

    def _predict(self) -> None:
        if self.model is None or self.image_path is None:
            return

        raw = self.class_var.get().strip()
        if not raw:
            messagebox.showwarning("警告", "请先填写类别名称")
            return

        self.class_names = [c.strip() for c in raw.split(",")]

        # 显示加载中
        self.result_main.config(text="🔄 正在预测...", fg=PRIMARY)
        self.result_detail.config(text="请稍候", fg=TEXT_SECONDARY)
        self.root.update()

        try:
            pred_class, confidence = predict_single_image(
                self.model, self.image_path, self.class_names
            )
            self.result_main.config(text=f"🌸 预测类别：{pred_class}", fg=SUCCESS)
            self.result_detail.config(
                text=f"置信度：{confidence:.2%}",
                fg=PRIMARY,
            )
            # 启用继续预测按钮
            self.btn_continue.config(state="normal")
        except Exception as e:
            self.result_main.config(text="❌ 预测失败", fg="#DC2626")
            self.result_detail.config(text=str(e), fg="#DC2626")

    def _continue_predict(self) -> None:
        """清空当前图片，保留模型，允许选择下一张继续预测。"""
        self.image_path = None
        self.photo = None

        # 重置图片状态
        self.img_status.config(text="❌ 未选择图片", fg=WARNING)
        self.preview_label.config(image="", text="请选择一张花卉图片")
        self.preview_label.place(relx=0.5, rely=0.5, anchor="center")

        # 重置结果
        self.result_main.config(text="等待预测...", fg=TEXT_SECONDARY)
        self.result_detail.config(text="", fg=TEXT_SECONDARY)

        # 禁用预测按钮，启用继续预测按钮
        self.btn_predict.config(state="disabled")
        self.btn_continue.config(state="disabled")

        # 自动弹出选择图片对话框
        self._select_image()


def main() -> None:
    root = tk.Tk()
    app = FlowerClassifierGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
