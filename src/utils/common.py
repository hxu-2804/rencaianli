import pandas as pd
# 显示所有行（不省略）
# pd.set_option('display.max_rows', None)
# # 显示所有列
# pd.set_option('display.max_columns', None)
# # 显示每一列的完整内容（不截断字符串）
# pd.set_option('display.max_colwidth', None)


def data_preprocess(data_path):
    df = pd.read_csv(data_path)
    # 删除无用特征
    df = df.drop(['StandardHours', 'Over18', 'EmployeeNumber'], axis=1)
    # 删除空值和重复数据
    df = df.dropna(how='any').drop_duplicates()
    return df

if __name__ == '__main__':

    df = data_preprocess('../../data/train.csv')
    print(df.info)
    print(df.head(5))