# 鍖楀笀澶х彔娴锋牎鍖?路 鏃犱汉鏈洪珮鍏夎氨鏍″洯鍦扮墿鍒嗙被

> 鐢?Headwall **Nano-Hyperspec**锛?00鈥?000 nm / 272 娉㈡ / 0.364 m GSD锛? 鏉℃帹鎵埅甯︼紝鍏?10.2 M 鍍忓厓锛?> 瀵?*鍖椾含甯堣寖澶у鐝犳捣鏍″尯**鍋氶€愬儚鍏冨湴鐗╁垎绫讳笌鍒跺浘銆?> 鏈粨搴撳彧鍖呭惈**浠ｇ爜銆佺粨鏋滅粺璁′笌鍥剧墖**锛屼笉鍚師濮嬫暟鎹笌涓棿缂撳瓨銆?
**馃憠 鐩存帴鐪嬬粨鏋滐細[`index.html`](index.html)锛堝崟鏂囦欢鑷寘鍚紝鍙绾挎墦寮€锛涗篃鍙紑鍚?GitHub Pages 娴忚锛?*

---

## 缁撴灉閫熻

| 鎸囨爣 | 鏁板€?|
|---|---|
| 鎬讳綋绮惧害 OA锛堢暀涓€ ROI 浜ゅ弶楠岃瘉锛?0 涓?ROI锛?| **88.29 %**锛圧BF SVM锛? 87.86 %锛圶GBoost锛?|
| Kappa | **0.852** / 0.846 |
| 鏈夋晥鍒跺浘闈㈢Н | 57.25 ha锛?318 脳 2836 px @ 0.364 m锛?|
| 绫诲埆鏁?| 10 绫伙紙姘翠綋銆佷箶鏈ㄣ€佽崏鍧€佷汉宸ヨ崏鐨€佹播闈掋€侀摵瑁呫€佸眿椤躲€佸鑳惰窇閬撱€佺█鐤忔琚€侀槾褰憋級 |
| 姘翠綋 / 浜哄伐鑽夌毊 / 寤虹瓚 閫愮被 PA | 1.00 / 0.94 / 0.95 |

<table>
<tr><th>绫诲埆</th><th>闈㈢Н (ha)</th><th>鍗犳瘮</th></tr>
<tr><td>涔旀湪/鏋楀湴</td><td align=right>28.92</td><td align=right>50.52%</td></tr>
<tr><td>鑽夊潽涓庝綆鐭琚?/td><td align=right>5.75</td><td align=right>10.05%</td></tr>
<tr><td>绾㈣壊濉戣兌璺戦亾</td><td align=right>5.53</td><td align=right>9.66%</td></tr>
<tr><td>姘存偿閾鸿/骞垮満</td><td align=right>5.12</td><td align=right>8.95%</td></tr>
<tr><td>姘翠綋</td><td align=right>5.02</td><td align=right>8.77%</td></tr>
<tr><td>寤虹瓚灞嬮《</td><td align=right>2.59</td><td align=right>4.53%</td></tr>
<tr><td>娌ラ潚璺潰</td><td align=right>2.40</td><td align=right>4.19%</td></tr>
<tr><td>浜哄伐鑽夌毊锛堣繍鍔ㄥ満锛?/td><td align=right>1.60</td><td align=right>2.80%</td></tr>
<tr><td>绋€鐤?鏋粍妞嶈</td><td align=right>0.31</td><td align=right>0.54%</td></tr>
</table>

---

## 鏁版嵁瀹屾暣鎬?
鏂偣缁紶**娌℃湁鎹熷潖浠讳綍鏁版嵁**锛?
* 6 鏉¤埅甯?ENVI 鏂囦欢瀛楄妭鏁颁笌 `.hdr` 绮剧‘鍚诲悎锛堝 `raw_1200` = 2 005 723 648 B锛夛紝鎶芥牱鏃?NaN/Inf/璐熷€?* 6 涓?GeoTIFF 鍓湰銆?0 m DSM锛?300 脳 5187锛夈€並ML 鑸嚎鍧囨甯?* 鍞竴鎹熷潖椤癸細`history/鈥?ENVI.5.6.2.zip.baiduyun.p.downloading`锛堝唴瀹瑰叏涓?`0x00` 鐨勭画浼犳畫楠革級锛屾寮忓畨瑁呭寘瀹屾暣锛屾棤褰卞搷

---

## 鏂规硶

```
6 鏉?ENVI 鑸甫 (11 GB)
 鈹溾攢鈶?閫愬甫 QA锛氬墧闄?400鈥?20 nm / >965 nm 浣庝俊鍣瘮娉㈡        鈫?272 鈫?245 娉㈡
 鈹溾攢鈶?鎸?hdr 鐨?map info 鍙嶇畻琛屽垪锛屾渶杩戦偦閲嶉噰鏍峰埌缁熶竴缃戞牸
 鈹?    EPSG:4326 / 0.364 m / 2318脳2836 px锛涢噸鍙犲尯鐢ㄣ€屽埌鏃犳晥鍖鸿窛绂汇€嶄紭鍏堟秷鎺ョ紳
 鈹溾攢鈶?40 缁?鍍忓厓鐗瑰緛锛? 璇婃柇娉㈡ + 14 鍏夎氨鎸囨暟 + 12 涓绘垚鍒?+ 6 绾圭悊
 鈹溾攢鈶?闈炵洃鐫?k-means(k=25) 鍒嗗壊 + 閫愮皣鐗╃悊璇婃柇
 鈹溾攢鈶?鐗╃悊瑙勫垯寮辨爣娉?鈫?SLIC(81 270 瓒呭儚绱? 缃俊搴﹀姞鏉冨叡璇? 鈹溾攢鈶?浜哄伐璋冩煡 40 涓?ROI锛堥€愬潡鐩鏍搁獙锛? 鈹溾攢鈶?鐣欎竴 ROI 浜ゅ弶楠岃瘉瀵规瘮 鏈€灏忚窛绂?/ SVM / RF / XGB / 1D-CNN
 鈹斺攢鈶?XGB+RF 姒傜巼闆嗘垚 鈫?瓒呭儚绱犳姇绁?鈫?ENVI / GeoTIFF / PNG / 闈㈢Н缁熻
```

**涓撲负鏃犲湴闈㈢湡鍊煎満鏅璁＄殑涓変釜鍋氭硶**

1. **寮辩洃鐫?+ 瓒呭儚绱犲叡璇?*锛氱墿鐞嗘寚鏁拌鍒欑粰鍑哄€欓€夛紝瓒呭儚绱犲唴鎸夌疆淇″害鎶曠エ锛屽帇鎺夋鐩愬櫔澹般€?2. **鐣欎竴 ROI 浜ゅ弶楠岃瘉锛圠ORO锛?*锛歊OI 鏄┖闂寸獥鍙ｏ紝缁濅笉璺ㄦ姌鎷嗗垎锛岄伩鍏嶇┖闂磋嚜鐩稿叧瀵艰嚧鐨勭簿搴﹁櫄楂樸€?3. **鐗╃悊鍙В閲婂垽鍒?*锛氭瘡涓被鍒兘缁欎簡鍙牳楠岀殑璋卞舰鍒ゆ嵁锛堝浜哄伐鑽夌毊鏃犵孩杈广€佺孩鐡?vs 濉戣兌璺戦亾鐨?660 nm 鍚告敹宸紓锛夈€?
---

## 鐩綍缁撴瀯

```
鈹溾攢鈹€ figures/                   # 鍥句欢锛堥暥宓屻€佹寚鏁般€丷OI 鏍搁獙銆佹贩娣嗙煩闃碘€︼級
鈹溾攢鈹€ results/
鈹?  鈹溾攢鈹€ stats.json             # 鍒嗙被闈㈢Н缁熻 + 浜ゅ弶楠岃瘉绮惧害
鈹?  鈹溾攢鈹€ loro_metrics.json      # 鐣欎竴 ROI 浜ゅ弶楠岃瘉缁撴灉
鈹?  鈹溾攢鈹€ weaklabel_metrics.json # 寮辨爣娉ㄦ睜璁粌鐨勬柟娉曞姣?鈹?  鈹溾攢鈹€ rubber_tile.json       # 璺戦亾 vs 绾㈢摝涓撻瀹為獙
鈹?  鈹溾攢鈹€ rois_final.json        # ROI 璋冩煡琛紙鍍忓厓鍧愭爣锛?鈹?  鈹斺攢鈹€ integrity.json         # 瀹屾暣鎬ф牳鏌ュ師濮嬬粨鏋?鈹溾攢鈹€ src/                       # 鍏ㄦ祦绋嬪彲澶嶇幇鑴氭湰锛堣涓嬶級
鈹斺攢鈹€ requirements.txt
```

### 鍏抽敭鑴氭湰

| 鑴氭湰 | 浣滅敤 |
|---|---|
| `src/rslib.py` | ENVI BSQ 鎳掑姞杞姐€佹尝娈?鍑犱綍淇℃伅瑙ｆ瀽銆佸揩閫熷嚭鍥?|
| `src/mosaic_io.py` | 闀跺祵绔嬫柟浣撹闂紙娉㈡鈫掓尝闀挎槧灏勩€佽鍒椻啍缁忕含搴︼級 |
| `src/step1_qa.py` | 閫愬甫 QA锛堝潎鍊?鏂瑰樊/鏋佸€?璐熷€?NaN锛変笌 quicklook |
| `src/step2_mosaic.py` | 缁熶竴缃戞牸閲嶉噰鏍枫€佹帴缂濅紭鍏堟潈銆侀暥宓屽啓鍏?|
| `src/step4_features.py` | 40 缁寸壒寰侊紙PCA 鍦?23 涓囧儚鍏冩牱鏈笂鎷熷悎锛?|
| `src/step12_labels.py` | 鐗╃悊瑙勫垯寮辨爣娉?+ SLIC 瓒呭儚绱犲叡璇?|
| `src/step17_rois_final.py` | ROI 璋冩煡琛ㄤ笌鏍搁獙 montage |
| `src/step18_dataset.py` | 璁粌/楠岃瘉鏍锋湰闆嗘瀯寤猴紙ROI 涓庤缁冩睜浜掓枼锛?|
| `src/step19_models.py` | 寮辨爣娉ㄦ睜涓婄殑 6 绉嶆ā鍨嬪姣?|
| `src/step26_cv_loro.py` | 鐣欎竴 ROI 浜ゅ弶楠岃瘉锛堜富缁撴灉锛?|
| `src/step24_final.py` | 鏈€缁堥泦鎴愬嚭鍥句笌浜у搧鍐欏嚭锛圗NVI/GeoTIFF/PNG锛?|
| `src/step21_rubber_tile.py` | 銆岀孩濉戣兌璺戦亾 vs 绾㈢摝灞嬮《銆嶄笓棰樺疄楠?|

---

## 蹇€熷紑濮?
```bash
pip install -r requirements.txt

# 鎶?6 鏉?ENVI 鑸甫锛坮aw_*_rd_rf_or + .hdr锛夋斁鍒?data/HSI/
python src/step1_qa.py
python src/step2_mosaic.py
python src/step4_features.py
python src/step12_labels.py
python src/step17_rois_final.py
python src/step18_dataset.py
python src/step26_cv_loro.py
python src/step24_final.py          # 浜у嚭 out/classification_final.{dat,tif,png}
```

鏃?GPU锛坕7-1360P / 16 GB锛変篃鍙畬鏁磋窇閫氾紱鍏ㄦ祦绋嬬害 1 灏忔椂銆?
---

## 灞€闄愶紙璇疯繛鍚岀粨鏋滀竴璧风湅锛?
1. 鏃犲湴闈㈠疄娴嬪厜璋?鏍锋柟锛岀簿搴︽槸鐩稿**鐩鍙傝€?*鐨勭簿搴︺€?2. 鑽夊潽 鈫?涔旀湪浠嶆湁娣锋穯锛圥A 0.41 / 0.87锛夛細12 鏈堟鍗堝お闃抽珮搴﹁浠?45掳銆佽崏鍧己鐏屾簤甯哥豢銆?3. 娌ラ潚 鈫?娣峰嚌鍦熸湰璐ㄦ槸浜害杩炵画浣擄紙UA 0.41鈥?.70锛夈€?4. 鍦板浘涓€岀孩鑹茶窇閬撱€?.53 ha 澶т簬瀹為檯锛堚増1.5鈥? ha锛夛紝閮ㄥ垎绾㈢摝灞嬮《琚鍒わ紱涓撶敤浜屽垎绫诲疄楠岃瘉鏄庝俊鎭噺鍏呰冻锛岀己鐨勬槸鏍囨敞瑕嗙洊銆?5. 闃村奖绫绘棤 ROI锛屾渶缁堝浘涓嶈緭鍑鸿绫汇€?6. 30 m DSM 涓?0.36 m 姝ｅ皠鐩稿樊 80 鍊嶅昂搴︼紝鏈弬涓庡垎绫荤壒寰併€?
---

## 寮曠敤涓庤鍙?
* 浠ｇ爜锛歁IT License锛堣 `LICENSE`锛?* 鏁版嵁锛氳绋嬫彁渚涳紝涓嶅湪鏈粨搴撳唴锛涘闇€澶嶇敤璇烽伒寰師濮嬫彁渚涙柟瑕佹眰
* 鑻ユ湰浠撳簱鏂规硶瀵逛綘鏈夊府鍔╋紝鍙紩鐢ㄥ叾涓殑鏂规硶鎻忚堪涓?`results/*.json` 涓殑绮惧害鏁板瓧

鍙傝€冩柟娉曪細Melgani & Bruzzone (2004) spectral SVM锛汬u et al. (2015) 1D-CNN锛?SuperPCA (TGRS 2018)锛汣hen & Guestrin (2016) XGBoost锛汫uyot & Baret (1988) 绾㈣竟浣嶇疆锛?Gitelson & Merzlyak (1994) NDVI705锛汳cFeeters (1996) NDWI锛汳erzlyak et al. (1999) PSRI銆?
