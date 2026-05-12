"""
加载训练好的 XGBoost 模型，对测试数据进行预测并计算 AUC。
"""
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

from src.utils.log import Logger
from train import preprocess_data, feature_engineering  # 复用预处理函数

# 日志
logging_obj = Logger(root_path='../../', log_name='test_attrition', level='info')
logger = logging_obj.get_logger()

# 文件路径
TEST_FILE = "../../data/test2.csv"
MODEL_PATH = "../../model/xgb_attrition.pkl"
ENCODER_PATH = "../../model/label_encoders.pkl"
SCALER_PATH = "../../model/scaler_attrition.pkl"


def predict_and_evaluate():
    logger.info("加载测试数据")
    test_df = pd.read_csv(TEST_FILE)
    test_df, cat_cols, num_cols = preprocess_data(test_df)
    y_true = test_df['Attrition']

    # 加载预处理器和模型
    label_encoders = joblib.load(ENCODER_PATH)
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)

    logger.info("进行特征转换")
    test_df, _, _ = feature_engineering(
        test_df, cat_cols, num_cols,
        label_encoders=label_encoders, scaler=scaler, is_train=False
    )

    X_test = test_df.drop(columns=['Attrition'])

    logger.info("开始预测")
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_true, y_prob)
    logger.info(f"测试集 AUC: {auc:.4f}")

    # 绘制 ROC 曲线
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'Test AUC = {auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve (Test Set)')
    plt.legend()
    plt.show()

    return auc


if __name__ == '__main__':
    auc = predict_and_evaluate()
    print(f"最终 AUC = {auc:.4f}")