import os
from spam_classifier import load_dataset, clean_text, CustomCountVectorizer, CustomMultinomialNB, predict_single
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

files = [
    'test_dataset_standard_100.csv',
    'test_dataset_kaggle_format.csv',
    'test_dataset_uci_format.tsv',
    'test_dataset_corporate_enron.csv',
    'test_dataset_vietnam_bilingual.csv'
]

print("=== 1. KIỂM TRA NẠP VÀ HUẤN LUYỆN TRÊN 5 DATASET TEST ===")
for f in files:
    df = load_dataset(f)
    counts = df['label'].value_counts().to_dict()
    df['cleaned'] = df['text'].apply(clean_text)
    valid = df[df['cleaned'] != ''].reset_index(drop=True)
    X_train, X_test, y_train, y_test = train_test_split(
        valid['cleaned'], valid['label'], test_size=0.2, random_state=42, stratify=valid['label']
    )
    vec = CustomCountVectorizer()
    X_tr = vec.fit_transform(X_train)
    X_te = vec.transform(X_test)

    nb_custom = CustomMultinomialNB(alpha=1.0)
    nb_custom.fit(X_tr, y_train)

    nb_sk = MultinomialNB(alpha=1.0)
    nb_sk.fit(X_tr, y_train)

    pred_c = nb_custom.predict(X_te)
    pred_s = nb_sk.predict(X_te)
    agreement = (pred_c == pred_s).mean() * 100.0

    print(f"[*] File: {f:<35} | Mẫu: {len(df):<3} | Phân bố: {counts}")
    print(f"    -> Train: {len(X_train)}, Test: {len(X_test)}, Từ vựng: {len(vec.vocabulary_)}, Đồng thuận Sklearn: {agreement:.1f}%\n")

print("=== 2. KIỂM TRA DỰ ĐOÁN TRÊN CÁC FILE TEST EMAIL ĐƠN LẺ (.txt) ===")
# Sử dụng model huấn luyện trên standard 100
df_std = load_dataset('test_dataset_standard_100.csv')
df_std['cleaned'] = df_std['text'].apply(clean_text)
valid_std = df_std[df_std['cleaned'] != ''].reset_index(drop=True)
vec_std = CustomCountVectorizer()
X_std = vec_std.fit_transform(valid_std['cleaned'])
nb_std = CustomMultinomialNB(alpha=1.0)
nb_std.fit(X_std, valid_std['label'])

email_files = [
    'test_email_spam_1.txt',
    'test_email_spam_2.txt',
    'test_email_ham_1.txt',
    'test_email_ham_2.txt'
]

for ef in email_files:
    with open(ef, 'r', encoding='utf-8') as file:
        content = file.read()
    res = predict_single(content, nb_std, vec_std)
    p = res.get('probabilities', {})
    print(f"[*] File: {ef:<25} -> Dự đoán: [{res['label'].upper()}] (Độ tin cậy: {res['confidence']*100:.1f}%) | Ham={p.get('ham',0)*100:.1f}% Spam={p.get('spam',0)*100:.1f}%")
