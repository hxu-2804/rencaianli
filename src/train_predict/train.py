"""
基于 XGBoost 的人才流失预测模型训练。
流程:
    1. 数据预处理
    2. EDA 探索（可选）
    3. 特征工程（编码、特征选择）
    4. 模型训练与评估
    5. 保存模型及编码器
"""
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from xgboost import XGBClassifier

from src.utils.log import Logger
from src.utils.common import data_preprocess  # 如果 common 不变，可独立编写预处理

# 中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 日志初始化
logging_obj = Logger(root_path='../../', log_name='train_attrition', level='info')
logger = logging_obj.get_logger()

# 数据路径
DATA_FILE = "../../data/train.csv"  # 建议将原始 train.csv 重命名

# 数据预处理
df = data_preprocess(DATA_FILE)


def preprocess_data(df):
    """数据预处理：丢弃无用列，处理单值列，编码目标变量"""
    # 丢弃 ID 列和单值列
    df = df.drop(columns=['EmployeeNumber', 'Over18', 'StandardHours'])

    # 目标变量编码（若为 Yes/No）
    if df['Attrition'].dtype == object:
        df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

    # 分离类别列与数值列
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols.remove('Attrition')  # 去掉目标列

    return df, cat_cols, num_cols


def feature_engineering(df, cat_cols, num_cols, label_encoders=None, scaler=None,
                        is_train=True):
    """
    特征工程：
    - 对类别变量进行 Label Encoding
    - 对数值变量进行标准化
    - 若 is_train=False，则使用传入的编码器和标准化器
    """
    df = df.copy()

    # 类别变量编码
    if label_encoders is None and is_train:
        label_encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
    else:
        for col in cat_cols:
            df[col] = label_encoders[col].transform(df[col].astype(str))

    # 数值变量标准化
    if scaler is None and is_train:
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
    else:
        df[num_cols] = scaler.transform(df[num_cols])

    return df, label_encoders, scaler


def eda(df):
    """简单的探索性数据分析（可选运行）"""
    logger.info("开始EDA探索")
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    df['Attrition'].value_counts().plot.pie(autopct='%1.1f%%')
    plt.title('离职/在职分布')

    plt.subplot(1, 2, 2)
    sns.countplot(x='Attrition', data=df)
    plt.title('离职/在职计数')
    plt.show()


def plot_roc(y_true, y_prob):
    """绘制 ROC 曲线"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'AUC = {auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.show()


def train_model(df, label_encoders, scaler):
    """使用 XGBoost 训练并评估，返回模型"""
    logger.info("开始模型训练")
    X = df.drop(columns=['Attrition'])
    y = df['Attrition']

    # 划分训练/验证集（保留时序无关）
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 训练 XGBoost
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
    )
    model.fit(X_train, y_train)

    # 验证集评估
    y_prob = model.predict_proba(X_val)[:, 1]
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    auc = roc_auc_score(y_val, y_prob)
    logger.info(f"验证集准确率: {acc:.4f}, AUC: {auc:.4f}")

    # 绘制 ROC
    plot_roc(y_val, y_prob)

    # 保存模型及预处理器
    joblib.dump(model, '../../model/xgb_attrition.pkl')
    joblib.dump(label_encoders, '../../model/label_encoders.pkl')
    joblib.dump(scaler, '../../model/scaler_attrition.pkl')
    logger.info("模型训练完成，模型及编码器已保存")

    return model


if __name__ == '__main__':
    logger.info("开始数据预处理")
    train_df = pd.read_csv(DATA_FILE)
    train_df, cat_cols, num_cols = preprocess_data(train_df)

    # 可选 EDA
    # eda(train_df)

    logger.info("开始特征工程")
    train_df, label_encoders, scaler = feature_engineering(
        train_df, cat_cols, num_cols, is_train=True
    )

    model = train_model(train_df, label_encoders, scaler)
    logger.info("训练流程全部完成")