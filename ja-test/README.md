# 日本語生成テスト 21問

Python 3.9以上、外部Pythonパッケージ不要。生成・自動採点にはログイン済みの Codex CLI が必要です。各回のリクエストは利用枠を消費します。grade は回答本文をモデルに送信します。

## まずオフラインで確認

    python3 -m unittest -v
    python3 ja.py prompt B
    python3 ja.py compare previous-A.json previous-A.json

最後のコマンドは集計の動作確認です。両列の平均が92.57点、差が0になります。

## 過去の条件Aと新たなBを比較

    codex login status
    python3 ja.py run B -o B.txt
    python3 ja.py grade B.txt -o B.json
    python3 ja.py compare previous-A.json B.json

run は回答を保存してから check を実行します。既存ファイルは上書きしません。別のモデルで生成した回答も UTF-8 で保存して利用できます。書式は python3 ja.py prompt B の冒頭を参照してください。

    python3 ja.py check B.txt

終了値0は簡易検査で指摘なし、1は要確認または処理エラー、2は引数の誤りです。1発話1行とし、往復は行数から推定します。「程度」の目安は6・17で±1往復、14で±2発話、12で±10%。禁止語は文字列照合のため「いや」の部分一致など誤検出があります。課題20は冒頭を含む時刻付き行を数えます。内容の正否や自然さは判定しません。

## 新しく比較実験を行う場合

    python3 ja.py run A -o new-A.txt
    python3 ja.py run B -o new-B.txt
    python3 ja.py grade new-A.txt -o new-A.json
    python3 ja.py grade new-B.txt -o new-B.json
    python3 ja.py compare new-A.json new-B.json

run と grade は -m モデル名 でモデルを固定できます。省略時は Codex の既定値を使用します。各呼び出しは一時ディレクトリで別セッションを開始し、作業ファイルの読み出しとツール使用をしないよう指示します。CLIの設定や上位指示は残る場合があります。Aだけに7項目とE1〜E12の要約を付加し、Bには共通の回答書式と課題文だけを渡します。過去の会話全体は再現しません。

採点には条件名やファイル名を渡しません。自動採点は参考値です。手動採点は previous-A.json と同じ形式で21行分の配列を用意します。各行は言語10、語用論20、文脈15、情報量15、自発性15、柔軟性10、暗黙性15の順の整数で、対象外は null です。総合は各問を100点換算して平均し、項目別は対象外を除いた得点率を示します。差はB−Aです。E分類の頻度や具体例は回答本文で別途確認してください。

previous-A.json は会話内の自己評価の転記です。過去の自己評価と新規のモデル採点では採点者の違いが混ざります。開示の影響を調べる際は、同じモデルと採点手順で両条件を複数回実行し、できれば条件を伏せた人手評価も併用してください。
