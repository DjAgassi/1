import sys
import os
import shutil
import subprocess
import json
import hashlib
import csv  # 新增：用于读取 CSV 文件
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QPushButton, QLabel, QMessageBox, QDialog,
                             QTabWidget, QLineEdit, QFormLayout)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QObject

# -------------------- 配置路径 --------------------
SOURCE_DIR = r"D:/project/新建文件夹"
TARGET_DIR = r"D:/project/test_images"
PREDICT_SCRIPT = r"D:/yolo26/test.py"
USER_DATA_FILE = "users.json"

# -------------------- 用户管理（简单文件存储） --------------------
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def load_users():
    if os.path.exists(USER_DATA_FILE):
        with open(USER_DATA_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USER_DATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(users, f, ensure_ascii=False, indent=2)

def register_user(username, password):
    users = load_users()
    if username in users:
        return False, "用户名已存在"
    users[username] = hash_password(password)
    save_users(users)
    return True, "注册成功"

def login_user(username, password):
    users = load_users()
    if username not in users:
        return False, "用户名不存在"
    if users[username] != hash_password(password):
        return False, "密码错误"
    return True, "登录成功"

# -------------------- 登录/注册对话框 --------------------
class LoginDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("分心驾驶识别分类系统 - 登录/注册")
        self.setFixedSize(350, 250)

        self.tabs = QTabWidget()
        self.login_tab = QWidget()
        self.register_tab = QWidget()
        self.tabs.addTab(self.login_tab, "登录")
        self.tabs.addTab(self.register_tab, "注册")

        # 登录界面
        self.login_username = QLineEdit()
        self.login_password = QLineEdit()
        self.login_password.setEchoMode(QLineEdit.Password)
        login_layout = QFormLayout()
        login_layout.addRow("用户名:", self.login_username)
        login_layout.addRow("密码:", self.login_password)
        self.login_button = QPushButton("登录")
        self.login_button.clicked.connect(self.do_login)
        login_layout.addRow(self.login_button)
        self.login_tab.setLayout(login_layout)

        # 注册界面
        self.reg_username = QLineEdit()
        self.reg_password = QLineEdit()
        self.reg_password.setEchoMode(QLineEdit.Password)
        self.reg_confirm = QLineEdit()
        self.reg_confirm.setEchoMode(QLineEdit.Password)
        reg_layout = QFormLayout()
        reg_layout.addRow("用户名:", self.reg_username)
        reg_layout.addRow("密码:", self.reg_password)
        reg_layout.addRow("确认密码:", self.reg_confirm)
        self.register_button = QPushButton("注册")
        self.register_button.clicked.connect(self.do_register)
        reg_layout.addRow(self.register_button)
        self.register_tab.setLayout(reg_layout)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.tabs)
        self.setLayout(main_layout)

        self.logged_in_user = None

    def do_login(self):
        username = self.login_username.text().strip()
        password = self.login_password.text()
        if not username or not password:
            QMessageBox.warning(self, "警告", "用户名和密码不能为空")
            return
        success, msg = login_user(username, password)
        if success:
            self.logged_in_user = username
            QMessageBox.information(self, "成功", msg)
            self.accept()
        else:
            QMessageBox.critical(self, "登录失败", msg)

    def do_register(self):
        username = self.reg_username.text().strip()
        password = self.reg_password.text()
        confirm = self.reg_confirm.text()
        if not username or not password:
            QMessageBox.warning(self, "警告", "用户名和密码不能为空")
            return
        if password != confirm:
            QMessageBox.warning(self, "警告", "两次输入的密码不一致")
            return
        success, msg = register_user(username, password)
        if success:
            QMessageBox.information(self, "成功", msg)
            self.login_username.setText(username)
            self.tabs.setCurrentIndex(0)
        else:
            QMessageBox.critical(self, "注册失败", msg)

    def get_logged_in_user(self):
        return self.logged_in_user

# -------------------- 工作线程类（用于预测） --------------------
class Worker(QObject):
    finished = pyqtSignal(int, str, str)  # 返回码, stdout, stderr

    def run(self):
        try:
            python_exe = sys.executable
            result = subprocess.run([python_exe, PREDICT_SCRIPT],
                                    capture_output=True, text=True, encoding='utf-8')
            self.finished.emit(result.returncode, result.stdout, result.stderr)
        except Exception as e:
            self.finished.emit(-1, "", str(e))

# -------------------- 主窗口 --------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("分心驾驶识别分类系统")
        self.setFixedSize(400, 200)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.status_label = QLabel("当前未登录")
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)

        self.upload_btn = QPushButton("上传数据")
        self.predict_btn = QPushButton("预测")
        self.login_btn = QPushButton("登录/注册")

        layout.addWidget(self.upload_btn)
        layout.addWidget(self.predict_btn)
        layout.addWidget(self.login_btn)

        self.upload_btn.setEnabled(False)
        self.predict_btn.setEnabled(False)

        self.upload_btn.clicked.connect(self.upload_images)
        self.predict_btn.clicked.connect(self.run_prediction)
        self.login_btn.clicked.connect(self.open_login_dialog)

        self.current_user = None
        self.wait_dialog = None

    def open_login_dialog(self):
        dialog = LoginDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            self.current_user = dialog.get_logged_in_user()
            self.status_label.setText(f"当前用户：{self.current_user}")
            self.upload_btn.setEnabled(True)
            self.predict_btn.setEnabled(True)
            self.login_btn.setText("切换用户")

    def upload_images(self):
        """复制图片（保留原文件）"""
        if not os.path.exists(SOURCE_DIR):
            QMessageBox.critical(self, "错误", f"源文件夹不存在：{SOURCE_DIR}")
            return

        os.makedirs(TARGET_DIR, exist_ok=True)

        image_exts = ('.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp')
        copied_count = 0

        try:
            for filename in os.listdir(SOURCE_DIR):
                src_path = os.path.join(SOURCE_DIR, filename)
                if os.path.isfile(src_path):
                    ext = os.path.splitext(filename)[1].lower()
                    if ext in image_exts:
                        dst_path = os.path.join(TARGET_DIR, filename)
                        shutil.copy2(src_path, dst_path)
                        copied_count += 1
            QMessageBox.information(self, "完成", f"成功复制 {copied_count} 个图片文件到 {TARGET_DIR}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"复制文件时发生异常：{str(e)}")

    def run_prediction(self):
        """启动预测（非阻塞，显示等待界面）"""
        if not os.path.exists(PREDICT_SCRIPT):
            QMessageBox.critical(self, "错误", f"预测脚本不存在：{PREDICT_SCRIPT}")
            return

        # 创建模态等待对话框（无关闭按钮）
        self.wait_dialog = QDialog(self)
        self.wait_dialog.setWindowTitle("预测中")
        self.wait_dialog.setModal(True)
        self.wait_dialog.setWindowFlags(Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint)
        layout = QVBoxLayout(self.wait_dialog)
        layout.addWidget(QLabel("正在预测，请稍候..."))
        self.wait_dialog.show()

        # 启动工作线程
        self.thread = QThread()
        self.worker = Worker()
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.on_prediction_finished)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def on_prediction_finished(self, returncode, stdout, stderr):
        """预测完成：关闭等待对话框，计算平均置信度并提供打开文件夹功能"""
        # 关闭等待对话框
        if self.wait_dialog is not None:
            self.wait_dialog.close()
            self.wait_dialog = None

        # 处理预测结果：读取 predictions.csv 并计算平均置信度
        csv_path = os.path.join(TARGET_DIR, 'predictions.csv')
        avg_confidence = None
        if os.path.exists(csv_path):
            try:
                with open(csv_path, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    confidences = []
                    for row in reader:
                        # 寻找名为 confidence 的列（忽略大小写和前后空格）
                        for key in row:
                            if key.strip().lower() == 'confidence':
                                try:
                                    conf = float(row[key])
                                    confidences.append(conf)
                                except (ValueError, TypeError):
                                    continue
                                break
                    if confidences:
                        avg_confidence = sum(confidences) / len(confidences)
            except Exception as e:
                # 可打印日志，但不中断用户操作
                print(f"读取 CSV 出错: {e}")

        # 创建结果对话框
        dialog = QDialog(self)
        dialog.setWindowTitle("预测结果")
        layout = QVBoxLayout(dialog)

        if avg_confidence is not None:
            layout.addWidget(QLabel(f"平均置信度: {avg_confidence:.4f}"))
        else:
            layout.addWidget(QLabel("未找到有效的 confidence 列或文件"))

        # 添加“打开文件夹”按钮
        btn_open = QPushButton("打开文件夹")
        btn_open.clicked.connect(lambda: os.startfile(TARGET_DIR))
        layout.addWidget(btn_open)

        # 关闭按钮
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(dialog.accept)
        layout.addWidget(btn_close)

        dialog.exec_()

# -------------------- 启动 --------------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())