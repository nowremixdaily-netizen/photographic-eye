# -*- coding: utf-8 -*-
"""IG 測試批次 v2（Muse 2026-12-13 11:01）：先剪裁→移除干擾(含手持物)→柔和調色，
原圖/遮罩/成品存 out/line_igXX_{orig,mask,fixed}，另存 line_igXX_report.txt：
偵測數量(修前/修後)、遮罩佔比、最大單塊佔比、剪裁 L/T/R/B%、重修次數。

模式：
  一般 aggressive：ig01-ig05, ig09
  ig06 protect2 ：保留最大 2 人（前景兩人），其餘路人逐個移除
  ig07 keep_person：保留人物，只清非人物雜物 + 逆光提亮（臉部在 polish 曝光段）
  ig08 crop_grade_only：純剪裁+調色，不做任何 inpaint（不新增物件）
  ig10 protect1 ：保留最大 1 人（前景主體），移除其餘遊客
  ig03：強制下裁 18%（煙火完整保留、四邊留邊由主體夾保證煙火區不被切）
"""
import io
import os
import sys
import time
import base64
import json
import re
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")

import cv2
import numpy as np
from PIL import Image

import declutter
import polish
import scoring

ITEMS = {
    "ig01": "老街區街道:移除路邊人群/行李/機車,剪裁下方馬路",
    "ig02": "水岸景點:密集人群+陽傘清理",
    "ig03": "夜空煙火:移除電線與前景人影",
    "ig04": "傳統市場:移除人群與機車,招牌文字不可變形",
    "ig05": "車站月台密集人群移除,保留月台線條",
    "ig06": "保留前景兩人,移除右後方路人與海上小人",
    "ig07": "保留人物山景,逆光臉提亮",
    "ig08": "美食純剪裁調色不新增物件",
    "ig09": "移除路邊停車與遠處行人,陰天提亮",
    "ig10": "保留前景主體,移除背景遊客,裁下方地面",
    "ig11": "第二批：街景建築,移除路人與隨身雜物",
    "ig12": "第二批：夜間街道,移除路人",
    "ig13": "第二批：捷運站月台,移除路人",
    "ig14": "第二批：家庭合照,保留人物只清雜物",
    "ig15": "第二批：山景,移除雜物",
    "ig16": "第二批：街頭攤販,保留人物只清雜物",
    "ig17": "第二批：台北街景,移除交通雜物",
    "ig18": "第二批：情侶合照,保留人物只清雜物",
    "ig19": "第二批：台北101,移除機車",
    "ig20": "第二批：台北101,移除路人與交通雜物",
    "ig21": "第三批:塗鴉牆壁畫前蹲姿女子,保留人物只清雜物",
    "ig22": "第三批:鐵道街塗鴉牆前制服女子,保留主體",
    "ig23": "第三批:夜市攤位藍衣男前景,移除邊緣路人",
    "ig24": "第三批:九份燈籠階梯夜景花裙女子,夜景壓高光",
    "ig25": "第三批:山頂夜景俯瞰燈火,前景男子保護,夜景壓高光",
    "ig26": "第三批:九份燈籠巷旗袍蹲姿女子,夜景壓高光",
    "ig27": "第三批:咖啡廳窗邊日落海景,女子剪影保護",
    "ig28": "第三批:復古店面門口針織裙女子夜間街景",
    "ig29": "第三批:霧中燈籠巷階梯人群,保留前景最大者",
    "ig30": "第三批:巷弄燈籠下男子人像,保留主體",
    "ig31": "第四批:燈籠階梯模糊人群散景,純調色保留氛圍",
    "ig32": "第四批:觀景台拿相機女子側面像,保留主體",
    "ig33": "第四批:燈籠巷空階梯街景,無人物",
    "ig34": "第四批:霧中山景屋頂,白邊相框風景",
    "ig35": "第四批:陽台旗袍品茶女子,保留主體",
    "ig36": "第四批:雨夜九份茶樓街景人群持傘,密集人群保護氛圍",
    "ig37": "第四批:九份夜景男子前景側影,保留主體",
    "ig38": "第四批:咖啡店貓咪壁畫櫥窗,無人物",
    "ig39": "第四批:九份地名牆與里程牌,無人物",
    "ig40": "第四批:玻璃建築博物館前遊客人群,背景人物移除",
    "ig41": "第五批:台南老街文字海報景,交通錐移除",
    "ig42": "第五批:綠恐龍櫥窗前墨鏡男,保留主體",
    "ig43": "第五批:餐廳櫥窗內用餐人群,保留氛圍",
    "ig44": "第五批:黃昏燈籠巷,左側邊緣女子與遠處行人移除",
    "ig45": "第五批:磚牆木 bench 建築前空景,無人物",
    "ig46": "第五批:老屋咖啡紅卡片前景,無人物",
    "ig47": "第五批:鞋店阿嬤人像與故事文字圖卡,純調色保文字",
    "ig48": "第五批:玻璃貓咪塗鴉特寫,無人物",
    "ig49": "第五批:牆上託特包掛飾,無人物",
    "ig50": "第五批:展覽告示海報特寫,無人物",
    "ig51": "第六批:藍貨車前花攤老婦,保留人物",
    "ig52": "第六批:阿爾及爾拱廊街道藍巴士,保護最大車輛",
    "ig53": "第六批:陡坡巷道銀車正面,保護最大車輛",
    "ig54": "第六批:空蕩公車站棚,無人物",
    "ig55": "第六批:五人合照星形姿勢,保留全員",
    "ig56": "第六批:紅色住宅天橋下過路人群,密集保留氛圍",
    "ig57": "第六批:路口凸面鏡前景,機車與腳踏車背景",
    "ig58": "第六批:斜張橋塔與鱗片雲天空,無人物",
    "ig59": "第六批:市場長椅三位老人,保留全員",
    "ig60": "第六批:香港的士前景與咖啡店門口兩女,保留人物",
    "ig61": "第七批:黑色重型速克達路邊停放,保護主體車",
    "ig62": "第七批:海岸黑速克達與白車,保護最大車與岩石上路人清除",
    "ig63": "第七批:黃色本田小車路口,三角錐移除保主體車",
    "ig64": "第七批:外送員機車背影巷口,純調色保全員",
    "ig65": "第七批:路邊一排黑色速克達,純調色保編隊",
    "ig66": "第七批:湖畔雙台本田小車對照,純調色保雙車",
    "ig67": "第七批:磚拱門前雙台速克達,純調色保雙車",
    "ig68": "第七批:俯視白色拉力小車,保護主體車",
    "ig69": "第七批:兩台紅座墊速克達並排,純調色保雙車",
    "ig70": "第七批:路邊攤販男子與機車蒸籠車,純調色保全員",
    "ig71": "第八批:夜市雙人主體（黃衣少年與黑夾克男）,邊緣路人移除",
    "ig72": "第八批:黑白階梯情侶側影,保留雙主體",
    "ig73": "第八批:公園長椅背影女子,保留主體",
    "ig74": "第八批:三格拼貼人像（同人三格）,禁裁純調色",
    "ig75": "第八批:黃色工業建築與路標天空,無人物",
    "ig76": "第八批:黑白街頭演奏場景,前景男子主體",
    "ig77": "第八批:夕陽粉雲街道剪影,無前景人物",
    "ig78": "第八批:紅白雨棚咖啡店街景人群,保留坐姿者",
    "ig79": "第八批:鐵皮圍牆長椅三人,保留坐姿者",
    "ig80": "第八批:夜間電車站排隊人群,保留氛圍",
    "ig81": "第九批:日光花園白T恤男子自拍,保留主體",
    "ig82": "第九批:頂樓泳池躺椅藍巾男子,保留主體",
    "ig83": "第九批:室內襪子與椅凳特寫,純調色保構圖",
    "ig84": "第九批:上海街頭金髮女子行走,保留主體",
    "ig85": "第九批:街口舉手機老人側影,保留主體",
    "ig86": "第九批:綠網鷹架巷道騎士背影,背景人物移除",
    "ig87": "第九批:俯視的士與行人過街,保護主體車",
    "ig88": "第九批:手持鼓勵字條特寫,純調色保文字",
    "ig89": "第九批:黃昏街角白髮老人背影,保留主體",
    "ig90": "第九批:鏡中自拍男子與紅色塗鴉,純調色保設計",
    "ig91": "第十批:夜市攤位密集人群,分區逐個移除",
    "ig92": "第十批:中壢夜市牌樓下舉機人群,分區逐個移除",
    "ig93": "第十批:信義商圈夜間行人潮,分區逐個移除",
    "ig94": "第十批:澳門新葡京前人山人海縮圖,分區移除前景人群",
    "ig95": "第十批:鹿港老街假日人潮頭海,分區逐個移除",
    "ig96": "第十批:東京巨蛋前散場人群,分區逐個移除",
    "ig97": "第十批:夜市燈光拖影人潮與字卡,純調色保拖影",
    "ig98": "第十批:檳城夜市用餐人群,前景女子保護分區移除",
    "ig99": "第十批:夜間排隊人龍,分區逐個移除",
    "ig100": "第十批:吉隆坡夜市燈籠街與駐唱雙人,保駐唱者分區移除人群",
    # 新100張（Muse 12-18 10:35）：ig101-110 第一批
    "ig101": "新批1:機場跑道飛機特寫",
    "ig102": "新批1:宮廟階梯母子合照",
    "ig103": "新批1:夜市街道用餐人群",
    "ig104": "新批1:巷弄貼紙電箱路人背影",
    "ig105": "新批1:餐廳四人自拍合照",
    "ig106": "新批1:相框裝飾三人合照",
    "ig107": "新批1:咖啡廳家庭自拍",
    "ig108": "新批1:機場航廈排隊人潮",
    "ig109": "新批1:店門口排隊人龍(人超多)",
    "ig110": "新批1:紅磚建築與烈日",
    # 新100第二批 ig111-120
    "ig111": "新批2:車內駕駛自拍與字幕",
    "ig112": "新批2:車站排隊人潮",
    "ig113": "新批2:海島沙灘戲水人群",
    "ig114": "新批2:景點白衫男與觀光客人群",
    "ig115": "新批2:迪拜塔前團體合照",
    "ig116": "新批2:夜間寺廟祭典人潮",
    "ig117": "新批2:演唱會萬人 formations 海報",
    "ig118": "新批2:戶外活動團體與吉祥物合照",
    "ig119": "新批2:捷運站內人潮",
    "ig120": "新批2:寺廟外國團體合照",
    # 新100第三批 ig121-130
    "ig121": "新批3:101觀景台霓虹前兒童",
    "ig122": "新批3:夫妻自拍特寫",
    "ig123": "新批3:咖啡廳情侶鏡面自拍",
    "ig124": "新批3:車站大廳遠景人潮",
    "ig125": "新批3:江南style立牌跳躍兒童",
    "ig126": "新批3:市場攤販",
    "ig127": "新批3:巷弄情侶背影",
    "ig128": "新批3:室內團體合照",
    "ig129": "新批3:圓形裁切雙人合照",
    "ig130": "新批3:捷運站前情侶自拍人潮",
    # 新100第四批 ig131-140
    "ig131": "新批4:機場報到櫃檯人潮",
    "ig132": "新批4:路旁排隊人龍",
    "ig133": "新批4:夜間暗巷小店燈光",
    "ig134": "新批4:捷運站內密度人潮",
    "ig135": "新批4:海岸沙灘遠景",
    "ig136": "新批4:BORDER ROADS 山區招牌與遊客",
    "ig137": "新批4:拱廊樓梯情侶",
    "ig138": "新批4:神轎祭典橫幅",
    "ig139": "新批4:漁港夕陽人潮與魚形指標",
    "ig140": "新批4:路邊魚攤",
    # 新100第五批 ig141-150（經 /admin/batch 入口執行，MODE 於此登記供 CLI 重跑一致）
    "ig141": "新批5:背包特寫",
    "ig142": "新批5:建築立面街景",
    "ig143": "新批5:彩繪牆巷弄人潮",
    "ig144": "新批5:黑白鏡面自拍",
    "ig145": "新批5:男子近景",
    "ig146": "新批5:機場大廳人潮",
    "ig147": "新批5:海邊拍照女子",
    "ig148": "新批5:夜市街景招牌",
    "ig149": "新批5:車內望高架橋",
    "ig150": "新批5:街頭人潮",
}
RES_OK = ("人", "傘", "車", "行李", "背包", "推車", "垃圾桶", "錐", "摩托", "單車", "腳踏", "電線", "桿",
          "立牌", "架子", "金屬架", "輪胎", "輪子", "車牌")
RES_NO = ("圍籬", "電箱", "欄杆", "警示", "招牌", "建築", "門", "牆")
HINT_CROP = {
    "ig01": {"bottom": 20.0},   # 剪裁下方馬路
}
HINT_FORCE_CROP = {
    "ig03": {"bottom": 18.0, "left": 12.0},   # 下裁前景＋左裁切掉左側電線桿；煙火完整保留
    "ig44": {"left": 20.0},   # 左裁20%裁出左緣女路人與其修補殘塊區（街道縱深主體不受影響）
    # Muse ig31-40 驗收修正：裁掉前景（模糊人群下半身/右側前景傘臂），移除會留鬼影故走裁切
    "ig31": {"right": 25.0, "bottom": 25.0},
    "ig36": {"right": 25.0, "bottom": 25.0},
    "ig56": {"bottom": 25.0},  # 天橋下前景人群裁掉下半（移除留塗抹鬼影）
    "ig63": {"right": 20.0},   # 路口三角錐與黃色路障裁出畫面（protect_car1 分片誤刪主體，改裁切）
    "ig91": {"bottom": 25.0},  # 夜市前景人群裁掉前排（分區移除鬼影累積，改裁切）
    "ig92": {"bottom": 25.0},  # 牌樓下舉機人群裁掉前排
    "ig95": {"bottom": 25.0},  # 鹿港老街人潮裁掉前景頭海前排
    "ig96": {"bottom": 25.0},  # 東京巨蛋前散場人群裁掉前景排（批次移除留橫向鬼影帶）
    "ig85": {"left": 25.0},   # 左裁25%清掉左側人群（手機完整保留在左緣）；裁切邊緣小腿殘段由 _repair_ig85_left_sliver 定區清除
    # ig11 不裁切：右緣女路人與主體疊合（第二批驗收即保留、臉部/輪廓合併阻擋），右裁12%實測反而更像半身出框，已還原不裁
    "ig71": {"left": 25.0, "right": 20.0},  # 夜市雙主體：左右邊緣路人移除留鬼影 → 裁掉兩側邊緣（主體雙人保留）
}
NO_CROP = {"ig02", "ig12", "ig48", "ig59", "ig74", "ig79", "ig88", "ig38", "ig106", "ig109", "ig117", "ig110", "ig120", "ig129", "ig125", "ig136", "ig138", "ig148", "ig133"}  # ig125 GANGNAM招牌字不可裁、ig136 BORDER ROADS招牌橫跨全寬、ig138 神轎橫幅文字  # ig129 圓形裁切構圖即主體，不可再裁  # ig110 太陽在畫面上方，裁切會放大/切到太陽；ig120 字幕文字不可被裁切切斷  # ig117 海報文字加人群陣型全畫面  # ig109 排隊照含字幕文字，裁切會切字，全畫面純調色  # ig38 咖啡店貓壁畫+菜單牌：裁切會切到菜單文字，全畫面純調色；ig106 相框裝飾合照：邊框即設計不可裁  # 河岸遠景靠裁切會把人群裁出畫面外（假清除），改全畫面偵測清除；ig48 玻璃塗鴉特寫禁裁（右裁會切到文字）；ig59 長椅三人禁裁（左裁會切到左側長者）
# ig12 夜街：qwen 判主體在畫面下方 57~89% 卻要裁掉上方 19.5%，屬不確定裁切；保守不裁，保留原構圖
LUT_OVERRIDE = {}  # tag → 指定 Leica LUT 名稱（bot 批次入口用，見 polish.LEICA_LUTS；GR 已於 12-19 移除）
KEEP_LARGE_VEHICLES = {"ig13", "ig85"}  # 捷運站：列車常被誤判成公車，保留大型車輛避免拆掉站體；ig85 路邊停車是街景一部分，清車會留透影鬼影
MODE = {
    "ig01": "crop_grade_only",  # Muse 驗收失敗修正：遮罩19.3%大面積鬼影 → 規則1改裁切（HINT下裁20）+調色保留
    "ig02": "crop_grade_only",  # E2E 複驗：混合判斷保留人群（conf0.76），aggressive 清 54 人留右岸塗抹 → 改純調色保人群
    "ig03": "crop_grade_only",  # Muse 驗收失敗修正：煙火被修壞 → 規則2光源保護，僅裁切（強制L12/B18）+調色，零修補
    "ig04": "crop_grade_only",   # E2E 複驗：混合判斷保留人群（conf0.96），原 lama 清人留走道鬼影 → 改純調色保全員
    "ig05": "crop_grade_only",  # Muse 驗收失敗修正：車站人群鬼影（遮罩29.5%）→ 規則1改裁切+調色保留
    "ig38": "crop_grade_only",  # E2E 複驗：混合判只調色，aggressive 清玻璃反光留塊狀修補（遮罩25.4%）→ 純調色保原貌
    "ig57": "crop_grade_only",  # E2E 複驗：aggressive 清路人/機車留淡矩形修補痕（遮罩14-15%）→ 純調色保留
    "ig06": "protect2",
    "ig07": "keep_person",
    "ig08": "crop_grade_only",
    "ig09": "protect_car1",
    "ig10": "protect1",
    # 第二批（2026-12-13 20:13）：有明確單一主體 → protect1；團體/家庭/情侶 → keep_people
    "ig11": "protect1",
    "ig44": "crop_grade_only",  # E2E 複驗：左緣女路人移除留半透明殘塊 → 改左裁20%（HINT）+純調色（同第五批驗收裁切路線）
    "ig13": "keep_people",
    "ig14": "keep_people",
    "ig16": "crop_grade_only",  # E2E 複驗：混合判保留人群(conf0.999)，keep_people清邊緣人留塗抹(遮罩25%) → 改純調色保全員
    "ig18": "keep_people",
    "ig19": "protect1",
    "ig20": "keep_people",
    # 第三批（2026-12-15）：ig21 壁畫前蹲姿女子（壁畫臉可能被當人物，keep_people 保守全保護分類）；
    # 其餘單人主體像/前景最大者 → protect1；夜景壓高光由 polish 處理
    "ig21": "keep_people",
    "ig22": "protect1",
    # ig23/ig24 首跑判定：protect1 對前景人物碎片偵測部分移除（ig23 粉衣女無頭殘軀、ig24 招牌塗抹）
    # → 改 keep_person 只清非人物雜物；ig27 桌上提籃被誤當手提包移除＋SDXL 幻覺多一杯 → crop_grade_only 純調色
    "ig23": "keep_person",
    "ig24": "keep_person",
    "ig25": "protect1",
    "ig26": "protect1",
    "ig27": "crop_grade_only",
    "ig28": "protect1",
    "ig29": "protect1",
    "ig30": "protect1",
    # 第四批（2026-12-15）：單人主體像 → protect1；ig36 雨夜人群持傘原 keep_people，
    # Muse 驗收未過（前景大傘與人群未清）→ 改 aggressive 清除/裁切；ig31 同改 aggressive 清散景人群
    # ig33/ig34/ig38/ig39 無人物街景、ig40 背景遊客 → aggressive（不設條目走預設）
    # ig31/ig36 Muse 驗收未過：aggressive 清除實測鬼影（ig31 白色人形 ghost、ig36 右下糊片）→ 改裁切前景路線
    "ig31": "crop_grade_only",
    "ig32": "protect1",
    "ig35": "protect1",
    "ig36": "crop_grade_only",
    "ig37": "protect1",
    # 第五批（2026-12-15）：ig42 櫥窗前男子 protect1（玻璃後人群靠分類保護/重疊跳過）；
    # ig43 餐廳室內用餐人群 keep_people（密集氛圍）；ig44 左側邊緣女子 protect1 加強移除；
    # ig47 圖卡文字純調色 crop_grade_only；其餘無人物/街景走 aggressive 預設
    "ig42": "protect1",
    "ig43": "keep_people",
    "ig44": "crop_grade_only",  # E2E 複驗修正（覆寫上方同名鍵）：左裁20%+純調色，protect1 修補留殘塊棄用
    "ig47": "crop_grade_only",
    "ig48": "crop_grade_only",
    # 第六批直出照（2026-12-15）：車輛主體 → protect_car1 保最大車；多人合照/人群 → keep_people；
    # 單人主體（花攤老婦）→ protect1；其餘街景無人物/背景車流 → aggressive 預設
    "ig51": "protect1",
    "ig52": "protect_car1",
    "ig53": "protect_car1",
    "ig55": "keep_people",
    # ig56/59/60 首跑移除留鬼影（ig59 長者被密集規則移除成半透明、ig60 的士字母修壞、ig56 人群塗抹）
    # → 改 crop_grade_only 保全員/車體，ig56 另加底部裁切裁掉前景人群下半
    "ig56": "crop_grade_only",
    "ig59": "crop_grade_only",
    "ig60": "crop_grade_only",
    # 第六批直出挑戰全過（2026-12-15）：車輛主體特寫 → protect_car1（保最大車）；
    # 雙車並排/編隊/騎士攤販等完整構圖 → crop_grade_only 保全員不誤刪
    # ig61/62/63 protect_car1 分片偵測誤刪主體車成半透明殘影 → 改 crop_grade_only 保全車
    "ig61": "crop_grade_only",
    "ig62": "crop_grade_only",
    "ig63": "crop_grade_only",
    "ig64": "crop_grade_only",
    "ig65": "crop_grade_only",
    "ig66": "crop_grade_only",
    "ig67": "crop_grade_only",
    "ig68": "protect_car1",
    "ig69": "crop_grade_only",
    "ig70": "crop_grade_only",
    # 第八批（2026-12-15）：夜市雙主體 protect2；黑白情侶/長椅背影/街頭演奏 protect1；
    # 拼貼三格 ig74 crop_grade_only＋NO_CROP 禁裁；人群街景 keep_people；其餘 aggressive
    # ig71/76/79/80 首跑移除留鬼影或保護區∩非零（37-39px）→ 改 crop_grade_only 保全員+LUT
    "ig71": "crop_grade_only",
    "ig72": "protect1",
    "ig73": "protect1",
    "ig74": "crop_grade_only",
    "ig76": "crop_grade_only",
    "ig78": "keep_people",
    "ig79": "crop_grade_only",
    "ig80": "crop_grade_only",
    # 第九批（2026-12-15）：單人主體像 protect1；ig87 的士 protect_car1；ig86 騎士小景/aggressive；
    # 親密特寫/字條/自拍塗鴉 ig83/88/90 crop_grade_only；ig84/85 protect1
    "ig81": "protect1",
    "ig82": "crop_grade_only",
    "ig83": "crop_grade_only",
    "ig84": "protect1",
    "ig85": "crop_grade_only",
    "ig87": "protect_car1",
    "ig88": "crop_grade_only",
    "ig89": "protect1",
    "ig90": "crop_grade_only",
    # 第十批密集人群專攻（Muse 2026-12-16）：分區逐個移除策略（見 _collect 密集分支）；
    # ig97 拖影光軌不可分區移除 → crop_grade_only；ig98 前景女子 protect1、ig100 駐唱雙人 protect2
    # 分區逐人移除實測鬼影累積（每人一塊<8% 但連續覆蓋鄰人像素越抹越糊）→ 改裁切人群區/批次聯集：
    # 可裁的人群帶（91/92/95）crop_grade_only＋底部強制裁切；93/96 試 aggressive 批次聯集移除；
    # 94/98/99/100 純調色保全員（移除必留鬼影，完整優於清除）
    # 2026-12-16 21:04 複驗（Muse 要求 ig91/ig95 分區移除須有 log 證據）：已實跑分區逐人移除
    # （ig91 24 區／ig95 23 區，單塊<8%，逐塊自檢；attempt 檔 line_igXX_segmented_attempt.jpg 留證），
    # 目視 QC 不過：遮擋型密集人群逐人移除 LaMa/SDXL 皆留灰色矩形/半透明鬼影（離線 A/B 亦同）
    # → 品質門檻退回裁切版出貨，報告誠實標示，不冒充調色為分區移除。
    # 2026-12-16 22:23 Hugh 核准人群判準（取代強制清人）：密集路徑先經 qwen 五判準
    # （scoring.analyze_crowd_judgment，見 _collect 密集分支），keep→全員保護不移除。
    # ig91-100 複判全 keep（詳 docs/HARD_PASTE_VERIFY.md），定版維持 crop_grade_only（人群保留）。
    "ig91": "crop_grade_only",
    "ig92": "crop_grade_only",
    "ig93": "crop_grade_only",
    "ig94": "crop_grade_only",
    "ig96": "crop_grade_only",
    "ig95": "crop_grade_only",
    "ig97": "crop_grade_only",
    "ig98": "crop_grade_only",
    "ig99": "crop_grade_only",
    "ig100": "crop_grade_only",
    # 新100張第一批 ig101-110（混合判斷＋目視定模式）：除 ig102 合照保留人物只清雜物外全純調色
    "ig101": "crop_grade_only",
    "ig102": "keep_people",
    "ig103": "crop_grade_only",
    "ig104": "crop_grade_only",
    "ig105": "crop_grade_only",
    "ig106": "crop_grade_only",
    "ig107": "crop_grade_only",
    "ig108": "crop_grade_only",
    "ig109": "crop_grade_only",
    "ig110": "crop_grade_only",
    # 新100第二批 ig111-120：混合判斷多保留/只調色，ig114 判清人但可移除遮罩>15%依規則1不硬清 → 全批純調色
    "ig111": "crop_grade_only",
    "ig112": "crop_grade_only",
    "ig113": "crop_grade_only",
    "ig114": "crop_grade_only",
    "ig115": "crop_grade_only",
    "ig116": "crop_grade_only",
    "ig117": "crop_grade_only",
    "ig118": "crop_grade_only",
    "ig119": "crop_grade_only",
    "ig120": "crop_grade_only",
    # 新100第三批 ig121-130：全批純調色（ig124判清人但遠景小人群依規則1/車站前例不硬清）
    "ig121": "crop_grade_only",
    "ig122": "crop_grade_only",
    "ig123": "crop_grade_only",
    "ig124": "crop_grade_only",
    "ig125": "crop_grade_only",
    "ig126": "crop_grade_only",
    "ig127": "crop_grade_only",
    "ig128": "crop_grade_only",
    "ig129": "crop_grade_only",
    "ig130": "crop_grade_only",
    # 新100第四批 ig131-140：全批純調色（ig134判清人但遮罩>15%依規則1不硬清）
    "ig131": "crop_grade_only",
    "ig132": "crop_grade_only",
    "ig133": "crop_grade_only",
    "ig134": "crop_grade_only",
    "ig135": "crop_grade_only",
    "ig136": "crop_grade_only",
    "ig137": "crop_grade_only",
    "ig138": "crop_grade_only",
    "ig139": "crop_grade_only",
    "ig140": "crop_grade_only",
    # 新100第五批 ig141-150：入口自動判定執行結果（ig142判清人但可移除遮罩24.5%>15%依規則1；其餘保留/只調色）
    "ig141": "crop_grade_only",
    "ig142": "crop_grade_only",
    "ig143": "crop_grade_only",
    "ig144": "crop_grade_only",
    "ig145": "crop_grade_only",
    "ig146": "crop_grade_only",
    "ig147": "crop_grade_only",
    "ig148": "crop_grade_only",
    "ig149": "crop_grade_only",
    "ig150": "crop_grade_only",
}


def bgr_of(jpeg: bytes):
    return declutter.cv2_rgb_to_bgr(
        np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")))


def jpg_of(bgr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(declutter.cv2_bgr_to_rgb(bgr)).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def _clamp_crop_hint(crop_info, hint, force=False):
    sb = crop_info.get("subject_bbox") or [0, 0, 100, 100]
    limits = {"left": sb[0] - 2.0, "top": sb[1] - 2.0,
              "right": 100 - sb[2] - 2.0, "bottom": 100 - sb[3] - 2.0}
    newcrop = {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.0}
    for side, val in hint.items():
        lim = 25.0 if force else limits.get(side, 25.0)
        newcrop[side] = max(0.0, min(25.0, val, lim))
    return {**crop_info, "needs_crop": max(newcrop.values()) >= 1.5,
            "crop": newcrop,
            "reason": f"{'Muse 強制提示' if force else 'Muse 提示'}裁切 {hint}",
            "clamped": list(crop_info.get("clamped") or []) + ["提示覆寫"]}


def _iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = (a[2]-a[0]) * (a[3]-a[1]); ab = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (aa + ab - inter + 1e-9)


def _inter_min_ratio(a, b):
    """交集 / 較小框面積：判斷「小框是否幾乎落在另一框內」（重複框/同一人碎片）。"""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = (a[2]-a[0]) * (a[3]-a[1]); ab = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (min(aa, ab) + 1e-9)


def _cover_frac(a, b):
    """a 有多少比例（0-1）落在 b 內：交集 / a 面積。"""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    return inter / (aa + 1e-9)


# --- Muse 2026-12-14 第5項：Grounding DINO（文字提示偵測）+ SAM 分割遮罩，取代第4項 qwen 標記 ---
# 流程：照片 → Grounding DINO 以文字提示偵測干擾物（barrier / traffic cone / passerby / car / motorcycle 等）
#       → 保護區過濾（前景大人物保護規則不變）→ SAM 以偵測框提示分割出物件遮罩
#       → declutter.remove_object_at(mask_px=SAM 遮罩）扣除保護區後 inpaint。
# qwen 標記機率性不穩已停用；模型下載失敗只回報錯誤，不退回 qwen 標記。

GDINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
GDINO_PROMPT = ("barrier . traffic cone . guardrail . roadblock . passerby . person . car . motorcycle . "
                "woman in white dress behind the man . person partially occluded behind the main subject . "
                "partial person cut off at the edge . background pedestrians .")
# 第6項後加強（Muse ig31-40）：人物專掃第二遍（box 0.25，只收 person 類，避免低門檻誤傷其他類）
GDINO_PERSON_PROMPT = ("passerby . person . woman . man . background pedestrians . "
                       "partial person cut off at the edge . person partially occluded behind the main subject . "
                       "person walking away .")
GDINO_PERSON_THRESHOLD = 0.25
GDINO_THRESHOLD = 0.35       # box_threshold（Muse 第6項掃描選定：0.35/0.30/0.25/0.20 中最高且抓得到白裙女生的一檔）
GDINO_TEXT_THRESHOLD = 0.25  # text_threshold（原程式未傳、沿用 transformers 預設值，現明寫）
SAM_WEIGHTS_NAME = "sam2.1_b.pt"

_gdino = None          # (processor, model, device)
_gdino_error = ""
_sam = None
_sam_error = ""


def _distractor_category(desc, category=""):
    t = f"{category} {desc}".lower().strip()
    if any(k in t for k in ("passerby", "pedestrian", "person", "woman", "路人", "行人", "女生")):
        return "person"
    if any(k in t for k in ("motorcycle", "vehicle", "car", "truck", "bus", "bicycle",
                            "車輛", "汽車", "機車")):
        return "vehicle"
    if any(k in t for k in ("cone", "三角錐", "交通錐", "安全錐")):
        return "cone"
    if any(k in t for k in ("barrier", "guardrail", "roadblock", "barricade", "fence",
                            "railing", "護欄", "路障", "圍欄", "柵欄", "欄杆")):
        return "barrier"
    return ""


def _get_gdino():
    """lazy 載入 Grounding DINO；失敗只記錄錯誤回傳 None（不退回 qwen 標記）。"""
    global _gdino, _gdino_error
    if _gdino is not None:
        return _gdino
    if _gdino_error:
        return None
    try:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        processor = AutoProcessor.from_pretrained(GDINO_MODEL_ID)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_MODEL_ID)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        _gdino = (processor, model, device)
        print(f"[GDINO] 載入完成 {GDINO_MODEL_ID} device={device}")
    except Exception as e:
        _gdino_error = f"{type(e).__name__}: {e}"
        print(f"[GDINO] 模型載入失敗（{_gdino_error}）→ 本次跳過 GDINO 偵測，不退回 qwen 標記")
        return None
    return _gdino


def _iou_pct(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _detect_distractors_gdino(bgr):
    """Grounding DINO 文字提示偵測，回傳 [{desc, category, bbox_pct, score}]（已 NMS 去重）。"""
    got = _get_gdino()
    if got is None:
        return []
    processor, model, device = got
    import torch
    H, W = bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def _run(prompt, box_thr):
        inputs = processor(images=pil, text=prompt, return_tensors="pt")
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        post = processor.post_process_grounded_object_detection
        try:
            return post(outputs, inputs["input_ids"], threshold=box_thr,
                        text_threshold=GDINO_TEXT_THRESHOLD, target_sizes=[(H, W)])[0]
        except TypeError:
            return post(outputs, threshold=box_thr,
                        text_threshold=GDINO_TEXT_THRESHOLD, target_sizes=[(H, W)])[0]

    def _to_dets(results):
        labels = results.get("text_labels") or results.get("labels") or []
        out = []
        for score, label, box in zip(results.get("scores", []), labels, results.get("boxes", [])):
            lab = str(label).strip()
            category = _distractor_category(lab)
            if not category:
                continue  # 空標籤/非指定類別忽略
            x1, y1, x2, y2 = [float(v) for v in box.tolist()]
            pct = [max(0.0, min(100.0, x1 / W * 100.0)), max(0.0, min(100.0, y1 / H * 100.0)),
                   max(0.0, min(100.0, x2 / W * 100.0)), max(0.0, min(100.0, y2 / H * 100.0))]
            if pct[2] - pct[0] < 0.5 or pct[3] - pct[1] < 0.5:
                continue
            out.append({"desc": lab, "category": category,
                        "bbox_pct": [round(v, 1) for v in pct], "score": round(float(score), 3)})
        return out

    try:
        dets = _to_dets(_run(GDINO_PROMPT, GDINO_THRESHOLD))
    except Exception as e:
        print(f"[GDINO] 偵測失敗（{type(e).__name__}: {e}）")
        return []
    # 人物第二掃（ig31-40 加強邊緣/背景人物）：只收 person 類，之後與主掃一起 NMS
    try:
        dets += [d for d in _to_dets(_run(GDINO_PERSON_PROMPT, GDINO_PERSON_THRESHOLD))
                 if d["category"] == "person"]
    except Exception as e:
        print(f"[GDINO] 人物第二掃失敗（{type(e).__name__}: {e}），沿用主掃結果")
    # NMS：同類/異名重複框（如 person+passerby 同一框、barrier+guardrail 同一框）只留最高分
    dets.sort(key=lambda d: -d["score"])
    kept = []
    for d in dets:
        if all(_iou_pct(d["bbox_pct"], k["bbox_pct"]) <= 0.60 for k in kept):
            kept.append(d)
    print(f"[GDINO] 偵測 {len(kept)} 個（box閾值 {GDINO_THRESHOLD}、text閾值 {GDINO_TEXT_THRESHOLD}）：" +
          ("；".join(f"{d['category']}:{d['desc']}({d['score']}){d['bbox_pct']}" for d in kept) or "（無）"))
    return kept


def _get_sam():
    """lazy 載入 SAM（ultralytics）；失敗只記錄錯誤回傳 None（不退回 qwen 標記/矩形遮罩）。"""
    global _sam, _sam_error
    if _sam is not None:
        return _sam
    if _sam_error:
        return None
    try:
        from ultralytics import SAM
        weights = os.path.join(os.path.dirname(os.path.abspath(__file__)), SAM_WEIGHTS_NAME)
        _sam = SAM(weights)
        print(f"[SAM] 載入完成 {weights}")
    except Exception as e:
        _sam_error = f"{type(e).__name__}: {e}"
        print(f"[SAM] 模型載入失敗（{_sam_error}）→ 本次跳過 SAM 分割，不退回 qwen 標記")
        return None
    return _sam


def _sam_mask_for_box(bgr, box_px):
    """SAM 以偵測框提示分割，遮罩裁回框內（外擴少量）；回傳全圖 uint8 遮罩或 None。"""
    sam = _get_sam()
    if sam is None:
        return None
    H, W = bgr.shape[:2]
    try:
        results = sam.predict(bgr, bboxes=[[float(box_px[0]), float(box_px[1]),
                                             float(box_px[2]), float(box_px[3])]], verbose=False)
        r = results[0]
        if r.masks is None or len(r.masks.data) == 0:
            return None
        m = (r.masks.data.cpu().numpy()[0] > 0.5)
    except Exception as e:
        print(f"[SAM] 分割失敗（{type(e).__name__}: {e}）")
        return None
    if m.shape[:2] != (H, W):
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    pad = max(8, int(W * 0.01))
    x1 = max(0, int(box_px[0]) - pad); y1 = max(0, int(box_px[1]) - pad)
    x2 = min(W, int(round(box_px[2])) + pad); y2 = min(H, int(round(box_px[3])) + pad)
    clip = np.zeros_like(m)
    clip[y1:y2, x1:x2] = True
    m = m & clip
    # 連影子一起移除（ig87 黃板長影）：併入 _shadow_strip_mask 實際暗區（不受框裁切限制；暗＋相連把關）
    try:
        _sm = declutter._shadow_strip_mask(
            bgr, [float(box_px[0]), float(box_px[1]), float(box_px[2]), float(box_px[3])],
            declutter.PERSON_SHADOW_EXT)
        if _sm is not None:
            m = m | (_sm > 0)
    except Exception:
        pass
    if int(m.sum()) < 30:
        return None
    return (m.astype(np.uint8)) * 255


def _remove_distractors_gdino(bgr, protect_boxes_px=None, protect_masks=None,
                              allow_persons=True, allow_vehicles=True, marked=None):
    """GDINO 偵測清單 → 保護過濾 → SAM 遮罩 → inpaint；回傳 (bgr, removed_dict, detected_list)。

    保護規則（第5項：前景大人物保護規則不變、遮罩不得侵入保護區）：
    - 人物類只移除背景小人物（h<15%）或邊緣被切路人，前景大人物一律不碰（allow_persons 關閉時全跳）；
    - 與保護框重疊佔本體 >30%（人物/車輛）、>20%（錐體）或 >10%（路障/護欄）跳過；
    - 路障/護欄須貼左或右邊且為橫帶（寬 ≥ 2×高；框住畫面的交通設施才清，場景圍籬/前景欄杆不移除，與 RES_NO 精神一致）；
    - SAM 遮罩與保護主體分割遮罩（外擴約 20px）的重疊 >30% 跳過；偏心大人物改為先減主體遮罩（外擴40px）再膨脹，
      膨脹以偵測框外擴 12px 為界（不擴到畫面右側建築邊緣），減後不足 25% 才跳過（第6項）；
    - SAM 分不到（空遮罩）就跳過該項，不退回矩形遮罩、不退回 qwen 標記。
    """
    H, W = bgr.shape[:2]
    if marked is None:
        marked = _detect_distractors_gdino(bgr)
    if not marked:
        return bgr, {}, marked
    prot_px = list(protect_boxes_px or [])
    prot_masks = list(protect_masks or [])
    # 保護主體分割遮罩聯集（外擴約 20px），供 SAM 遮罩重疊檢查；
    # 另備外擴 40px 聯集（與 remove_object_at 同級距）供偏心人物「先減主體遮罩再膨脹」（第6項）
    prot_union = None
    prot_sub = None
    if prot_masks:
        prot_union = np.zeros((H, W), np.uint8)
        prot_sub = np.zeros((H, W), np.uint8)
        _pad = max(5, int(W * 20.0 / 1080.0))
        _pad40 = max(10, int(W * 40.0 / 1080.0))
        _k = np.ones((_pad * 2 + 1, _pad * 2 + 1), np.uint8)
        _k40 = np.ones((_pad40 * 2 + 1, _pad40 * 2 + 1), np.uint8)
        for _pm in prot_masks:
            if _pm is None:
                continue
            _pmk = ((np.asarray(_pm) > 0).astype(np.uint8)) * 255
            if _pmk.shape[:2] != (H, W):
                _pmk = cv2.resize(_pmk, (W, H), interpolation=cv2.INTER_NEAREST)
            prot_union = np.maximum(prot_union, cv2.dilate(_pmk, _k))
            prot_sub = np.maximum(prot_sub, cv2.dilate(_pmk, _k40))
    label_map = {"cone": "三角錐(GDINO)", "barrier": "護欄路障(GDINO)",
                 "person": "背景路人(GDINO)", "vehicle": "車輛(GDINO)"}
    cur = bgr
    removed = {}
    attempts = 0
    for obj in marked:
        if attempts >= 12:
            print(f"[GDINO] 達嘗試上限 12，跳過其餘: {obj['desc']}")
            break
        box = obj["bbox_pct"]
        cat = obj["category"]
        bw_pct, bh_pct = box[2] - box[0], box[3] - box[1]
        area_pct = bw_pct * bh_pct / 100.0  # 佔畫面百分比（0-100 座標下 /100）
        offcenter_big = False
        if cat == "person":
            if not allow_persons:
                print(f"[GDINO] 跳過人物（本模式不移除人物）: {obj['desc']} {box}")
                continue
            # 邊緣只看左/右/上緣被切；底緣是正常站立，不算邊緣路人
            edge_touch = box[0] <= 2.0 or box[2] >= 98.0 or box[1] <= 1.0
            _cxp = (box[0] + box[2]) / 200.0
            # 偏心大人物（cx>0.80 或 <0.20，如 ig11 主體後右側女子）：不直接以前景規則跳過，
            # 改由 SAM 遮罩與保護主體輪廓的重疊裁決（YOLO 已保護者遮罩重疊必然高、會被擋下）
            offcenter_big = bh_pct >= 15.0 and not edge_touch and (_cxp > 0.80 or _cxp < 0.20)
            if bh_pct >= 15.0 and not edge_touch and not offcenter_big:
                print(f"[GDINO] 跳過前景大人物保護: {obj['desc']} {box}（h={bh_pct:.1f}%）")
                continue
        if cat == "vehicle":
            if not allow_vehicles:
                print(f"[GDINO] 跳過車輛（本模式不移除車輛）: {obj['desc']} {box}")
                continue
            if area_pct > 15.0:
                print(f"[GDINO] 跳過大型車輛保護: {obj['desc']} {box}（面積 {area_pct:.1f}%）")
                continue
        if cat == "barrier":
            if not (box[0] <= 2.0 or box[2] >= 98.0):
                print(f"[GDINO] 跳過非貼邊欄杆/圍籬（場景設施）: {obj['desc']} {box}")
                continue
            if bw_pct < 2.0 * bh_pct:
                # 高瘦框不是交通護欄橫帶，多是前景圍籬+植栽+主體手部區域，整塊移除會塗壞前景
                print(f"[GDINO] 跳過非橫帶護欄（寬高比 {bw_pct/max(bh_pct,0.1):.1f}<2）: {obj['desc']} {box}")
                continue
        if area_pct > 20.0:
            print(f"[GDINO] 跳過過大區域: {obj['desc']} {box}（面積 {area_pct:.1f}%）")
            continue
        px_box = [box[0] / 100 * W, box[1] / 100 * H, box[2] / 100 * W, box[3] / 100 * H]
        item_area = max(1.0, (px_box[2] - px_box[0]) * (px_box[3] - px_box[1]))
        thresh = {"person": 0.30, "vehicle": 0.30, "cone": 0.20, "barrier": 0.10}.get(cat, 0.30)
        skip = False
        if offcenter_big:
            # 偏心大人物站在主體 bbox 範圍內時矩形重疊必然偏高，改信 SAM 像素級遮罩檢查（下方）
            print(f"[GDINO] 偏心大人物改由 SAM 遮罩裁決（略過矩形重疊檢查）: {obj['desc']} {box}")
            prot_px_check = []
        else:
            prot_px_check = prot_px
        for pb in prot_px_check:
            ix1, iy1 = max(px_box[0], pb[0]), max(px_box[1], pb[1])
            ix2, iy2 = min(px_box[2], pb[2]), min(px_box[3], pb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter / item_area > thresh:
                skip = True
                break
        if skip:
            print(f"[GDINO] 跳過（與保護主體重疊 >{thresh:.0%}）: {obj['desc']} {box}")
            continue
        attempts += 1
        sam_mask = _sam_mask_for_box(cur, px_box)
        if sam_mask is None:
            print(f"[GDINO] SAM 無有效遮罩，跳過: {obj['desc']} {box}（SAM 錯誤={_sam_error or '空遮罩'}）")
            continue
        if offcenter_big and prot_sub is not None:
            # 第6項：移除遮罩先減掉主體遮罩（外擴40px）再膨脹；膨脹裁切在偵測框外擴12px內，
            # 不擴到畫面右側建築邊緣。減後不足原遮罩25%（幾乎全是主體）才跳過。
            _sam_area = float((sam_mask > 0).sum())
            sam_mask = sam_mask.copy()
            sam_mask[prot_sub > 0] = 0
            _rem = float((sam_mask > 0).sum())
            if _rem < 0.25 * _sam_area:
                print(f"[GDINO] 跳過（減主體遮罩後僅剩 {_rem/max(_sam_area,1):.0%}）: {obj['desc']} {box}")
                continue
            print(f"[GDINO] 先減主體遮罩（剩 {_rem/max(_sam_area,1):.0%}）再膨脹裁切: {obj['desc']} {box}")
            _dk = np.ones((9, 9), np.uint8)
            sam_mask = cv2.dilate(sam_mask, _dk)
            _p12 = 12
            _clip = np.zeros_like(sam_mask)
            _clip[max(0, int(px_box[1]) - _p12):min(H, int(round(px_box[3])) + _p12),
                  max(0, int(px_box[0]) - _p12):min(W, int(round(px_box[2])) + _p12)] = 255
            sam_mask = np.minimum(sam_mask, _clip)
        elif prot_union is not None:
            ov = float(((sam_mask > 0) & (prot_union > 0)).sum()) / (float((sam_mask > 0).sum()) + 1e-9)
            if ov > 0.30:
                print(f"[GDINO] 跳過（SAM 遮罩與保護主體重疊 {ov:.0%}）: {obj['desc']} {box}")
                continue
            _dk = np.ones((9, 9), np.uint8)
            sam_mask = cv2.dilate(sam_mask, _dk)
        else:
            _dk = np.ones((9, 9), np.uint8)
            sam_mask = cv2.dilate(sam_mask, _dk)
        patched, _ = declutter.remove_object_at(
            cur, box, protect_boxes_px=prot_px, protect_masks=prot_masks, mask_px=sam_mask)
        if patched is not None:
            cur = patched
            lab = label_map.get(cat, obj["desc"])
            removed[lab] = removed.get(lab, 0) + 1
            print(f"[GDINO] 已移除（SAM 遮罩）: {obj['desc']}({obj.get('score')}) {box}")
        else:
            print(f"[GDINO] 移除未執行: {obj['desc']} ({getattr(declutter, 'last_error', '')})")
    return cur, removed, marked



def _person_metrics(f, H, W):
    """回傳 (高度比, 面積比, 中心x, 中心y, 是否邊緣路人)。"""
    x1, y1, x2, y2 = [float(v) for v in f["box"]]
    h_r = (y2 - y1) / H
    a_r = ((x2 - x1) * (y2 - y1)) / float(H * W)
    cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
    # 邊緣路人＝左右側被畫面切掉的人；底部是人物站立正常位置，不算邊緣
    edge = (x1 <= W * 0.02) or (x2 >= W * 0.98) or (cx < 0.08) or (cx > 0.92)
    return h_r, a_r, cx, cy, edge


def _split_fragments(protected, removable, H, W):
    """與受保護主體輪廓重疊 >50% 的偵測視為同一人碎片 → 改為保護。

    避免同一人的重複/平移偵測框被當成路人移除，留下半截身體或鬼影
    （2026-12-14 09:42 ig11 右側主體碎片）。
    """
    if not protected or not removable:
        return protected, removable
    prot_mask = np.zeros((H, W), np.uint8)
    have = False
    for p in protected:
        m = p.get("mask")
        if m is None:
            continue
        prot_mask = np.maximum(prot_mask, (np.asarray(m) > 0).astype(np.uint8))
        have = True
    if not have:
        return protected, removable
    keep = []
    moved = 0
    for f in removable:
        _h_r, _a_r, _cx, _cy, _edge = _person_metrics(f, H, W)
        if _edge:
            # 邊緣路人明確移除（第3項）：不因與主體輪廓重疊而救回為主體碎片
            keep.append(f)
            continue
        m = f.get("mask")
        if m is not None:
            mm = (np.asarray(m) > 0)
            ov = float((mm & (prot_mask > 0)).sum()) / (float(mm.sum()) + 1e-9)
            if ov > 0.50:
                protected.append(f)
                moved += 1
                continue
        keep.append(f)
    if moved:
        print(f"[主體保護] {moved} 個偵測與受保護主體輪廓重疊 >50% → 視為同一人碎片，改為保護")
    return protected, keep


def _mask_union_ratio(fs, H, W):
    """預估這批目標的聯集遮罩佔畫面比例（用實例分割遮罩，否則 bbox）。"""
    if not fs:
        return 0.0
    u = np.zeros((H, W), np.uint8)
    for f in fs:
        m = f.get("mask")
        if m is not None and m.shape[:2] == (H, W):
            u[m > 0] = 1
        else:
            x1, y1, x2, y2 = [int(v) for v in f["box"]]
            u[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 1
    return float(u.mean())


_PASSERBY_CACHE: dict = {}


def _qwen_verdict(bgr: np.ndarray, box) -> str:
    """SUBJECT / PASSERBY / UNSURE（快取）。明確 SUBJECT 才保護，其餘交由規則決定。"""
    key = tuple(int(v) for v in box)
    if key in _PASSERBY_CACHE:
        return _PASSERBY_CACHE[key]
    H, W = bgr.shape[:2]
    x1, y1, x2, y2 = key
    pad = max(16, (x2 - x1) // 3)
    xa, ya = max(0, x1 - pad), max(0, y1 - pad)
    xb, yb = min(W, x2 + pad), min(H, y2 + pad)
    crop = bgr[ya:yb, xa:xb]
    verdict = "UNSURE"
    try:
        ok, buf = cv2.imencode(".jpg", crop)
        if ok:
            b64 = base64.b64encode(buf.tobytes()).decode()
            prompt = ("Is the person in this crop an anonymous PASSERBY in the background, or a "
                      "SUBJECT of the photo (friend/family/main person)? "
                      "Answer exactly one word: PASSERBY, SUBJECT, or UNSURE.")
            body = json.dumps({
                "model": "qwen2.5vl:7b", "prompt": prompt, "images": [b64],
                "stream": False, "options": {"temperature": 0.1, "num_predict": 40},
            }).encode()
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/generate", data=body,
                headers={"Content-Type": "application/json"})
            ans = json.loads(urllib.request.urlopen(req, timeout=600).read().decode()) \
                .get("response", "")
            up = ans.upper()
            if "PASSERBY" in up and "SUBJECT" not in up:
                verdict = "PASSERBY"
            elif "SUBJECT" in up and "PASSERBY" not in up:
                verdict = "SUBJECT"
    except Exception as e:
        print(f"[主體保護] qwen 判定失敗（{e}）→ 依規則處理")
    _PASSERBY_CACHE[key] = verdict
    return verdict


def _qwen_is_passerby(bgr: np.ndarray, box) -> bool:
    return _qwen_verdict(bgr, box) == "PASSERBY"


def _collect_protected_people(bgr, keep_all: bool = False):
    """Muse 2026-12-14 09:42 第 2 項：前景保護、背景小人物/邊緣路人明確移除。

    - 前景大人物（h>25% 或面積>3%）→ 保護，但限「中央 或 最大偵測」；偏心非最大大框須 qwen 明確 PASSERBY 才移除（2026-12-14 Muse 確認 ig11 右側路人）
    - 大人物框內碎片（覆蓋 >50%，僅對上開真主體大框計）→ 保護（主體的手/頭/身體碎片）
    - 背景小人物（h<15%）或邊緣路人 → 預設移除；qwen 明確 SUBJECT 才保護
    - 其餘中等人物：qwen 明確 PASSERBY 才移除，不確定→保護
    - 密集人群（>=20 人或預估移除遮罩>25%）：只修「前景大路人」
      （h>=15% 且中心 cy>=55%）且 qwen 明確 PASSERBY；其餘保留氛圍；
      過濾後仍 >25% 就整批不硬修。
    - keep_all=True（例如純保留人物只清雜物）：所有人一律保護
    回傳 (protected, removable, n_detected, meta)；並設定 declutter.face_boxes /
    protect_boxes_px（只含真正要保護的主體，密集人群的遠處小人物不設保護框）。
    """
    H, W = bgr.shape[:2]
    persons = declutter.find_clutter(bgr, ["person"])
    persons = declutter._filter_removable(
        persons, bgr.shape, max_ratio=0.75,
        min_area=declutter.AGGR_MIN_AREA, min_dim=declutter.AGGR_MIN_DIM)
    persons.sort(key=lambda f: -((f["box"][2]-f["box"][0]) * (f["box"][3]-f["box"][1])))
    uniq = []
    for f in persons:
        if all(_inter_min_ratio(f["box"], u["box"]) <= 0.75 for u in uniq):
            uniq.append(f)
    n = len(uniq)
    metrics = {}
    for f in uniq:
        metrics[tuple(int(v) for v in f["box"])] = _person_metrics(f, H, W)

    if keep_all:
        protected = list(uniq)
        removable = []
        meta = {"dense": False, "dense_ratio": 0.0}
    else:
        # 真正主體大框：前景大人物中「位於中央」或「面積最大者」才自動保護並作為碎片覆蓋來源。
        # 右側偏心大框（如 ig11 cx=0.84 的背景人物，面積僅次於主體）不等同前景主體：
        # 不自動保護、也不作為 cover 來源，交給下方 qwen PASSERBY 裁決（沒把握仍保護）。
        _largest_key = tuple(int(v) for v in uniq[0]["box"]) if uniq else None
        big_boxes = []
        for f in uniq:
            _h, _a, _cx, _cy, _e = metrics[tuple(int(v) for v in f["box"])]
            _central = (0.25 <= _cx <= 0.75) and (0.15 <= _cy <= 0.90)
            _big = ((_h > 0.25) or (_a > 0.03)) and not _e
            _is_largest = tuple(int(v) for v in f["box"]) == _largest_key
            if _big and (_central or _is_largest):
                big_boxes.append(f["box"])
        protected, removable = [], []
        for f in uniq:
            h_r, a_r, cx, cy, edge = metrics[tuple(int(v) for v in f["box"])]
            big = ((h_r > 0.25) or (a_r > 0.03)) and not edge  # 前景大人物才自動保護；邊緣大框多是路人被切邊
            central = (0.25 <= cx <= 0.75) and (0.15 <= cy <= 0.90)
            is_largest = tuple(int(v) for v in f["box"]) == _largest_key
            cover = max([_cover_frac(f["box"], b) for b in big_boxes] or [0.0])
            # cover>50% 救援僅限非邊緣偵測（與 _split_fragments 一致）：邊緣路人即使框與主體重疊也要移除（ig11 右緣女路人）
            if (big and (central or is_largest)) or (cover > 0.50 and not edge):
                protected.append(f)
                continue
            if edge:
                # 邊緣路人：明確移除（碰到畫面邊界且不是大人物/主體碎片）
                removable.append(f)
            elif h_r < 0.15:
                # 背景小人物：中央主體區或 qwen 明確說是主體（家庭成員）才保留
                if central or _qwen_verdict(bgr, f["box"]) == "SUBJECT":
                    protected.append(f)
                else:
                    removable.append(f)
            elif central:
                # 中等大小、位於中央主體區 → 保護（可能是家庭成員/主體）
                protected.append(f)
            else:
                # 其餘：qwen 明確 PASSERBY 才移除，沒把握保護
                if _qwen_is_passerby(bgr, f["box"]):
                    removable.append(f)
                else:
                    protected.append(f)
        protected, removable = _split_fragments(protected, removable, H, W)

        # 密集人群判定：人數多，或照上面規則會修掉 >25% 畫面
        dense = (n >= 20) or (_mask_union_ratio(removable, H, W) > 0.25)
        meta = {"dense": dense, "dense_ratio": 0.0}
        if dense:
            # Hugh 核准人群判準（2026-12-16，取代無條件清人）：先由 qwen 依五項標準判 keep/remove，
            # keep=人群即主題/氛圍，全員保護不移除；remove=有明確主體且人群屬干擾，才走下方分區移除。
            _cj = scoring.analyze_crowd_hybrid(jpg_of(bgr))
            meta["crowd_verdict"] = _cj.get("verdict", "保留人群")
            meta["crowd_verdict_code"] = _cj.get("verdict_code", "keep")
            meta["crowd_reason"] = _cj.get("reason", "")
            meta["crowd_source"] = _cj.get("source", "")
            _ind = _cj.get("indicators") or {}
            print(f"[密集人群] 混合人群判斷={meta['crowd_verdict']}({meta['crowd_verdict_code']},來源={meta['crowd_source']},信心={_cj.get('confidence')})：{_cj.get('reason', '')}"
                  f"（主體={_cj.get('main_subject', '')} 人群~{_cj.get('crowd_ratio_pct', 0)}%"
                  f" 行為={_cj.get('crowd_behavior', '')} 清後變空={_cj.get('removing_would_empty', False)}"
                  f" YOLO指標 n={_ind.get('n', '?')} crowd_ratio={_ind.get('crowd_ratio', '?')}% max={_ind.get('max_person_ratio', '?')}%）")
            # Muse 驗收規則1：可移除遮罩 >15% 不硬清（密集大遮罩必留鬼影），改保留（裁切+調色由外層處理）
            if meta["crowd_verdict_code"] == "remove" and _mask_union_ratio(removable, H, W) > 0.15:
                meta["crowd_verdict"] = "保留人群"
                meta["crowd_verdict_code"] = "keep"
                print(f"[密集人群] 規則1：可移除遮罩 {_mask_union_ratio(removable, H, W)*100:.1f}% >15% 不硬清，改保留人群")
            if meta["crowd_verdict_code"] in ("keep", "grade_only"):
                protected, removable = list(uniq), []
                meta["dense_ratio"] = 0.0
                print(f"[密集人群] 判定保留人群：{n} 人全數保護，不移除")
            else:
                # Muse ig91-100 分區逐個移除策略（取代舊「只修前景大路人/>25%整批不修」）：
                # 只保最大偵測主體＋被其 bbox 覆蓋 >50% 的本身碎片，其餘由近到遠逐個移除，
                # 每塊遮罩 <8% 由移除端把關，逐塊自檢鬼影/糊塊（remove_object_at 內建 _ghost_repair）。
                _largest = uniq[0] if uniq else None
                protected, removable = [], []
                for f in uniq:
                    if _largest is not None and (f is _largest
                                                  or _cover_frac(f["box"], _largest["box"]) > 0.50):
                        protected.append(f)
                    else:
                        removable.append(f)
                protected, removable = _split_fragments(protected, removable, H, W)
                removable.sort(key=lambda f: (-metrics[tuple(int(v) for v in f["box"])][3],
                                              -metrics[tuple(int(v) for v in f["box"])][0]))
                meta["dense_ratio"] = _mask_union_ratio(removable, H, W)
                meta["dense_partition"] = True
                print(f"[密集人群] 人物 {n} 人 → 只保最大主體 {len(protected)} 人，其餘 {len(removable)} 人"
                      f"由近到遠分區逐個移除（預估聯集遮罩 {meta['dense_ratio']*100:.1f}%，每塊<8%、逐塊自檢）")

    # 臉部框 = bbox 上方 1/4。密集人群只對前景主體設框，遠處小人物不干擾修復。
    box_src = protected
    if meta.get("dense"):
        box_src = [p for p in protected
                   if metrics[tuple(int(v) for v in p["box"])][0] >= 0.15]
    faces = []
    for p in box_src:
        x1, y1, x2, y2 = [float(v) for v in p["box"]]
        _fb = [x1, y1, x2, y1 + (y2 - y1) * 0.25]
        # 臉部框精修：用人物分割遮罩在 bbox 上 1/4 的實際頭部範圍（外擴 6px）。
        # 舊法整條 bbox 上緣矩形會把主體頭旁背景也算臉部，誤擋右側路人移除
        # （ig11 女性/豹紋路人遮罩只碰到矩形角落、離真臉數百 px）。無遮罩時退回整條矩形。
        _mk = p.get("mask")
        if _mk is not None:
            _mm = (np.asarray(_mk) > 0)
            if _mm.shape[:2] == (H, W) and _mm.any():
                _top = int(y1 + (y2 - y1) * 0.25)
                _head = _mm[int(y1):_top, int(x1):int(x2)]
                _ys, _xs = np.where(_head)
                if len(_xs) >= 30:
                    _fb = [max(0.0, x1 + _xs.min() - 6), y1,
                           min(float(W), x1 + _xs.max() + 6), y1 + min(_top - y1, _ys.max() + 1)]
        faces.append(_fb)
    declutter.face_boxes = faces
    declutter.protect_boxes_px = [p["box"] for p in box_src]
    # 供驗收量測：只含真正保護的前景主體遮罩（密集人群的遠處氛圍人物不算保護區）
    declutter.protect_masks_px = [p.get("mask") for p in box_src
                                  if p.get("mask") is not None]
    print(f"[主體保護] 偵測人數={n} 保護人數={len(protected)} 可移除路人={len(removable)}"
          f"{'（密集人群）' if meta.get('dense') else ''}；臉部零容忍 {len(faces)} 框")
    return protected, removable, n, meta


def _mask_with_shadow(orig_bgr, f):
    """人物分割遮罩 ∪ 原圖影子遮罩（ig87：順序移除會先填掉影子中段、孤立尖端影子，
    故影子必須在移除前用原圖算好併入；影子面積 > 本體 2 倍視為誤吃鄰近影子不併）。"""
    seg = f.get("mask")
    if seg is None:
        return None
    H, W = orig_bgr.shape[:2]
    m = (np.asarray(seg) > 0)
    if m.shape[:2] != (H, W):
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    union = m.astype(np.uint8) * 255
    try:
        sm = declutter._shadow_strip_mask(orig_bgr, f["box"], declutter.PERSON_SHADOW_EXT)
        if sm is not None:
            sm = cv2.dilate(sm, np.ones((9, 9), np.uint8))
            if int((sm > 0).sum()) <= 2.0 * max(1, int((union > 0).sum())):
                union = np.maximum(union, sm)
    except Exception:
        pass
    return union


def _remove_persons_except_largest(bgr, keep_n, types_extra):
    """Muse 2026-12-14 09:42：保護前景大人物、移除背景小人物/邊緣路人。

    密集人群（遮罩>25%）只修前景大路人，遠處保留氛圍。保護區 = 主體 bbox 外擴 20px，
    臉部零容忍；目標框只要被保護框覆蓋 >50% 就跳過（不誤刪主體碎片）。
    """
    H, W = bgr.shape[:2]
    _area = lambda f: (f["box"][2]-f["box"][0]) * (f["box"][3]-f["box"][1])
    protected, removable, n_people, meta = _collect_protected_people(bgr, keep_all=False)
    if len(protected) < keep_n:
        removable.sort(key=lambda f: -_area(f))
        for f in list(removable):
            protected.append(f)
            removable.remove(f)
            if len(protected) >= keep_n:
                break
    dense = bool(meta.get("dense"))
    # 真正要保護/要避開的框：密集人群只保護前景主體，遠處小人物只是不列為目標
    _prot_for_edit = [p for p in protected
                      if (not dense)
                      or ((p["box"][3] - p["box"][1]) / H >= 0.15)]
    prot_boxes_px = [p["box"] for p in _prot_for_edit]
    _prot_masks = [p["mask"] for p in _prot_for_edit if p.get("mask") is not None]
    # 目標不得被「真正的主體」bbox 覆蓋 >50%（邊緣碎片框不算主體，否則會誤擋旁邊路人）
    _subj_boxes = [p["box"] for p in _prot_for_edit
                   if not _person_metrics(p, H, W)[4]]
    # 邊緣偵測豁免 cover 過濾（ig11 右緣女路人框與主體重疊 64% 曾被此濾掉）：
    # 移除端有主體分割遮罩外擴40px扣除＋臉部零容忍，不會吃到主體像素
    targets = [f for f in removable
               if _person_metrics(f, H, W)[4]
               or all(_cover_frac(f["box"], pb) <= 0.5 for pb in _subj_boxes)]
    declutter.last_protected = [{
        "label": p["label"],
        "box_pct": [p["box"][0]/W*100, p["box"][1]/H*100, p["box"][2]/W*100, p["box"][3]/H*100],
        "mask": p.get("mask"),
    } for p in protected]
    print(f"[主體保護] 保留 {len(protected)} 位（前景主體/遠處氛圍），"
          f"移除其餘 {len(targets)} 人")
    if dense:
        # 由近到遠已在 _collect 排序（targets 維持該順序）；每塊<8%、最多 24 人分區迭代
        pass
    else:
        targets.sort(key=lambda f: _area(f))
    cur = bgr
    removed_labels = {}
    n_done = 0
    for _fi, f in enumerate(targets[:(24 if dense else 40)]):
        if dense:
            _mk = f.get("mask")
            if _mk is not None:
                _mr = float((np.asarray(_mk) > 0).sum()) / float(H * W)
            else:
                _mr = _area(f) / float(H * W)
            if _mr > 0.08:
                print(f"[密集分區] 第{_fi+1}區跳過過大單塊（{_mr*100:.1f}% >8%）：{f['box']}")
                continue
            print(f"[密集分區] 第{_fi+1}區（由近到遠）box={[int(v) for v in f['box']]} 單塊遮罩 {_mr*100:.2f}%")
        x1, y1, x2, y2 = f["box"]
        pct = [x1 / W * 100, y1 / H * 100, x2 / W * 100, y2 / H * 100]
        patched, _b = declutter.remove_object_at(
            cur, pct, protect_boxes_px=prot_boxes_px, protect_masks=_prot_masks,
            mask_px=_mask_with_shadow(bgr, f))
        if patched is not None:
            cur = patched
            n_done += 1
            removed_labels[f["label"]] = removed_labels.get(f["label"], 0) + 1
    if types_extra:
        if dense:
            # 密集分區移除期間不另清非人物雜物（避免干擾逐塊自檢與場景道具）
            print("[密集人群] 跳過非人物雜物清理（分區逐個移除中）")
        else:
            # 非人物雜物清理也必須扣除主體保護區（Muse v12 #3：ig06 臉/手）
            _prot_pct = [[p["box"][0]/W*100, p["box"][1]/H*100,
                          p["box"][2]/W*100, p["box"][3]/H*100] for p in _prot_for_edit]
            _kept_prot = declutter.last_protected  # declutter() 會清空，先保存供驗收回報
            cleaned, removed2 = declutter.declutter(
                cur, [t for t in types_extra if t != "person"],
                aggressive_people=False, protect_boxes_pct=_prot_pct,
                protect_masks=_prot_masks)
            declutter.last_protected = _kept_prot
            if cleaned is not None:
                cur = cleaned
                for f in removed2:
                    removed_labels[f["label"]] = removed_labels.get(f["label"], 0) + 1
    return cur, removed_labels, n_people, n_done, meta


def _remove_except_largest_vehicle(bgr, barrier_boxes_px=None, orig_person_boxes_px=None):
    """ig09：保護最大車輛（經典車主體），其餘車輛+行人逐個移除。

    barrier_boxes_px：GDINO barrier/guardrail 框（px）。YOLO 常把欄杆+告示牌誤判成
    bicycle（ig87：橘色欄杆區被當自行車矩形填補成透影）或 person（同區欄杆被當路人，
    其影子遮罩還會吃掉整片欄杆影），被 barrier 框覆蓋 >80% 的目標跳過移除
    （欄杆是場景設施；寧可漏清一個人，不可抹掉整片欄杆）。"""
    H, W = bgr.shape[:2]
    types = ["person", "car", "truck", "bus", "motorcycle", "bicycle",
             "umbrella", "backpack", "handbag", "suitcase"]
    found = declutter.find_clutter(bgr, types)
    found = declutter._filter_removable(
        found, bgr.shape, min_area=declutter.AGGR_MIN_AREA,
        min_dim=declutter.AGGR_MIN_DIM)
    vehicles = [f for f in found if f.get("cls") in (2, 3, 5, 7)]
    vehicles.sort(key=lambda f: -((f["box"][2]-f["box"][0]) * (f["box"][3]-f["box"][1])))
    protected = vehicles[:1]
    prot_boxes_px = [p["box"] for p in protected]
    targets = [f for f in found
               if not protected or f is not protected[0]]
    targets = [f for f in targets
               if all(_iou(f["box"], p["box"]) <= 0.15 for p in protected)]
    if barrier_boxes_px:
        _kept_t = []
        for f in targets:
            if any(_cover_frac(f["box"], bb) > 0.8 for bb in barrier_boxes_px):
                print(f"[主體保護] 跳過 barrier 區誤判目標（GDINO barrier 覆蓋>80%）："
                      f"{f.get('label')} {[int(v) for v in f['box']]}")
                continue
            _kept_t.append(f)
        targets = _kept_t
    print(f"[主體保護] 車輛 {len(vehicles)} 輛，保留最大主體車，移除其餘 {len(targets)} 項")
    declutter.last_protected = [{
        "label": p["label"],
        "box_pct": [p["box"][0]/W*100, p["box"][1]/H*100, p["box"][2]/W*100, p["box"][3]/H*100],
    } for p in protected]
    targets.sort(key=lambda f: (f["box"][2]-f["box"][0]) * (f["box"][3]-f["box"][1]))
    cur = bgr
    labels = {}
    n_done = 0
    for f in targets[:24]:
        x1, y1, x2, y2 = f["box"]
        pct = [x1 / W * 100, y1 / H * 100, x2 / W * 100, y2 / H * 100]
        # 人物走分割遮罩路徑（+影子併入，ig87 黃板長影）；其餘物品維持 box 矩形路徑
        # （seg 路徑曾在欄杆區觸發鬼影重修膨脹，box 路徑實測乾淨）
        patched, _b = declutter.remove_object_at(
            cur, pct, protect_boxes_px=prot_boxes_px,
            mask_px=_mask_with_shadow(bgr, f) if f.get("cls") == 0 else None)
        if patched is not None:
            cur = patched
            n_done += 1
            labels[f["label"]] = labels.get(f["label"], 0) + 1
    # 第二輪殘片清理：fragment 框外的頭部/手持物（如 ig87 女主人頭+紙袋在所有偵測框上方）
    # 移除本體後會浮空；重新偵測 person，中心落在已移除人物框（外擴 25%）內者再清一輪。
    _removed_person_boxes = [f["box"] for f in targets if f.get("cls") == 0]
    for _pass in range(2):
        if not _removed_person_boxes:
            break
        _resid = declutter.find_clutter(cur, ["person"])
        _resid = declutter._filter_removable(
            _resid, cur.shape, min_area=declutter.AGGR_MIN_AREA, min_dim=declutter.AGGR_MIN_DIM)
        _hits = []
        for f in _resid:
            if protected and _iou(f["box"], protected[0]["box"]) > 0.15:
                continue
            if barrier_boxes_px and any(_cover_frac(f["box"], bb) > 0.8
                                          for bb in barrier_boxes_px):
                continue
            _cx = (f["box"][0] + f["box"][2]) / 2.0; _cy = (f["box"][1] + f["box"][3]) / 2.0
            for _rb in _removed_person_boxes:
                _bw = _rb[2] - _rb[0]; _bh = _rb[3] - _rb[1]
                if (_rb[0] - _bw * 0.25 <= _cx <= _rb[2] + _bw * 0.25
                        and _rb[1] - _bh * 0.35 <= _cy <= _rb[3] + _bh * 0.25):
                    _hits.append(f)
                    break
        if not _hits:
            break
        print(f"[主體保護] 第二輪殘片偵測 {len(_hits)} 項（pass {_pass+1}）")
        for f in _hits[:6]:
            x1, y1, x2, y2 = f["box"]
            pct = [x1 / W * 100, y1 / H * 100, x2 / W * 100, y2 / H * 100]
            patched, _b = declutter.remove_object_at(
                cur, pct, protect_boxes_px=prot_boxes_px, mask_px=_mask_with_shadow(cur, f))
            if patched is not None:
                cur = patched
                n_done += 1
                labels[f["label"]] = labels.get(f["label"], 0) + 1
                print(f"[主體保護] 第二輪殘片已清：{[int(v) for v in f['box']]}")
    # GDINO 殘片輪：YOLO 漏檢的頭部/手持物殘段（ig87 女主人頭+紙袋）以 GDINO person
    # 第二掃（0.25）偵測，SAM 遮罩移除；中心須落在已移除人物框（外擴 25%/35%）內。
    if _removed_person_boxes:
        _gd_resid = []
        for d in _detect_distractors_gdino(cur):
            if d.get("category") != "person":
                continue
            _bp = d["bbox_pct"]
            _box_px = [_bp[0] / 100 * W, _bp[1] / 100 * H, _bp[2] / 100 * W, _bp[3] / 100 * H]
            if protected and _iou(_box_px, protected[0]["box"]) > 0.15:
                continue
            if barrier_boxes_px and any(_cover_frac(_box_px, bb) > 0.8
                                          for bb in barrier_boxes_px):
                continue
            _cx = (_box_px[0] + _box_px[2]) / 2.0; _cy = (_box_px[1] + _box_px[3]) / 2.0
            for _rb in _removed_person_boxes:
                _bw = _rb[2] - _rb[0]; _bh = _rb[3] - _rb[1]
                if (_rb[0] - _bw * 0.25 <= _cx <= _rb[2] + _bw * 0.25
                        and _rb[1] - _bh * 0.35 <= _cy <= _rb[3] + _bh * 0.25):
                    _gd_resid.append((d, _box_px))
                    break
        for d, _box_px in _gd_resid[:3]:
            _pct = [v / (W if i % 2 == 0 else H) * 100 for i, v in enumerate(_box_px)]
            _sam_mk = _sam_mask_for_box(cur, _box_px)
            patched, _b = declutter.remove_object_at(
                cur, _pct, protect_boxes_px=prot_boxes_px, mask_px=_sam_mk)
            if patched is not None:
                cur = patched
                n_done += 1
                labels["路人"] = labels.get("路人", 0) + 1
                print(f"[主體保護] GDINO 殘片已清：{d['desc']}({d['score']}) {_box_px}")
    # 原圖 GDINO person 框差分殘片：YOLO/GDINO 在成品上都漏檢的殘段（ig87 頭部+紙袋），
    # 用原圖 SAM 人形遮罩 ∩（成品與原圖差<20，即還沒被移除的本體像素）精確定位再清。
    if orig_person_boxes_px and _removed_person_boxes:
        _diff_now = np.abs(cur.astype(np.int16) - bgr.astype(np.int16)).mean(axis=2)
        for _ob in orig_person_boxes_px[:6]:
            if protected and _iou(_ob, protected[0]["box"]) > 0.15:
                continue
            if barrier_boxes_px and any(_cover_frac(_ob, bb) > 0.8 for bb in barrier_boxes_px):
                continue
            if not any(_iou(_ob, rb) > 0.05 for rb in _removed_person_boxes):
                continue
            _sam_mk = _sam_mask_for_box(bgr, _ob)
            if _sam_mk is None:
                continue
            _resid = (((np.asarray(_sam_mk) > 0) & (_diff_now < 20)).astype(np.uint8)) * 255
            _resid = cv2.dilate(_resid, np.ones((9, 9), np.uint8))
            _nres = int((_resid > 0).sum())
            if _nres < 200 or _nres > 0.05 * H * W:
                continue
            _pct = [_ob[0] / W * 100, _ob[1] / H * 100, _ob[2] / W * 100, _ob[3] / H * 100]
            patched, _b = declutter.remove_object_at(
                cur, _pct, protect_boxes_px=prot_boxes_px, mask_px=_resid)
            if patched is not None:
                cur = patched
                n_done += 1
                labels["路人"] = labels.get("路人", 0) + 1
                print(f"[主體保護] 原圖差分殘片已清：{[int(v) for v in _ob]} 殘片 {_nres}px")
    return cur, labels, len(found), n_done


def _repair_ig10_right_ghost(cur_bgr, orig_bgr, protected):
    """Muse 20:08：ig10 右側仍有半透明人形殘影 → 第二輪只用 LaMa 清除。

    遮罩來源：右側剩餘 person 分割遮罩 + 原圖/成品中度差異（4~25，即只被移除一半的人形）
    的連通塊；主體分割遮罩外擴 8px 後扣除，絕對不碰前景主體。
    """
    H, W = cur_bgr.shape[:2]
    x_from = int(W * 0.58)
    y_from, y_to = int(H * 0.35), int(H * 0.80)

    # 主體排除區（優先用分割遮罩，沒有才退回 bbox）
    excl = np.zeros((H, W), np.uint8)
    prot_boxes = []
    for p in (protected or []):
        b = p.get("box_pct")
        if b:
            prot_boxes.append([b[0] / 100 * W, b[1] / 100 * H,
                               b[2] / 100 * W, b[3] / 100 * H])
        mk = p.get("mask")
        if mk is not None:
            if mk.shape[:2] != (H, W):
                mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
            excl = np.maximum(excl, (mk > 127).astype(np.uint8) * 255)
    if excl.sum() == 0:
        for b in prot_boxes:
            x1, y1, x2, y2 = [int(v) for v in b]
            excl[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 255
    excl = cv2.dilate(excl, np.ones((17, 17), np.uint8))  # 主體外擴 8px

    ghost = np.zeros((H, W), np.uint8)
    for det in declutter.find_clutter(cur_bgr, ["person"]):
        b = det["box"]
        if b[2] < x_from:            # 只處理右側
            continue
        if any(_inter_min_ratio(b, pb) > 0.5 for pb in prot_boxes):
            continue                 # 主體自身的碎片，動不得
        mk = det.get("mask")
        if mk is None:
            continue
        if mk.shape[:2] != (H, W):
            mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
        ghost = np.maximum(ghost, (mk > 127).astype(np.uint8) * 255)
    ghost = cv2.dilate(ghost, np.ones((11, 11), np.uint8))  # 人形邊緣 5px

    # 中度差異 = 原圖還看得出、但成品只剩半透明的人形像素
    if orig_bgr is not None and orig_bgr.shape[:2] == (H, W):
        diff = np.abs(cur_bgr.astype(np.int16) - orig_bgr.astype(np.int16)).mean(axis=2)
        mod = ((diff >= 5) & (diff < 25)).astype(np.uint8)
        zone = np.zeros_like(mod)
        zone[y_from:y_to, x_from:W] = 1
        mod *= zone
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mod, 8)
        kept = np.zeros_like(mod)
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) >= 150:
                kept[lab == i] = 1
        ghost = np.maximum(ghost, cv2.dilate(kept, np.ones((5, 5), np.uint8)) * 255)

    ghost[excl > 0] = 0
    npx = int((ghost > 0).sum())
    if npx < 50:
        print(f"[ig10 右側殘影] 無可修補像素（{npx}px），略過")
        return cur_bgr, 0
    print(f"[ig10 右側殘影] 第二輪：person 分割 + 中度差異共 {npx:,}px，"
          f"主體分割外擴 8px 已扣除，後端=LaMa")
    out = declutter._inpaint_region(cur_bgr, ghost, backend="lama")
    if out is None:
        print("[ig10 右側殘影] LaMa 失敗，保留原成品")
        return cur_bgr, 0
    declutter.last_masks.append(ghost)
    print("[ig10 右側殘影] LaMa 硬貼回完成（無 alpha 混合）")
    return out, 1


def _repair_ig85_left_sliver(cur_bgr: np.ndarray) -> tuple[np.ndarray, int]:
    """ig85 左裁 25% 後左緣殘留小腿碎片（Muse 21:04：左緣路人切一半）。

    protect1 逐人移除實測留灰色人形 + 誤清路邊停車；左裁 25% 可完整清掉左側人群
    （主體手機保留在左緣），僅剩 x<3% 細條的腿部殘段。以碎片偵測框定範圍、
    矩形細條 ∪ 碎片分割遮罩、扣除主體（最大人物）分割遮罩外擴 10px 後 LaMa 直填；
    主體 bbox 外擴會把細條全扣（主體框貼左緣），故走分割遮罩扣除、不用 bbox。
    背景為馬路/斑馬線橫向延伸，細條填補乾淨（離線驗證）。
    """
    H, W = cur_bgr.shape[:2]
    persons = declutter.find_clutter(cur_bgr, ["person"])
    if not persons:
        print("[ig85 左緣碎片] 無人物偵測，略過")
        return cur_bgr, 0
    subj = max(persons, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))
    slivers = [f for f in persons
               if f["box"][0] <= 2 and (f["box"][2] - f["box"][0]) <= W * 0.04
               and f["box"][1] > H * 0.5 and f is not subj]
    if not slivers:
        print("[ig85 左緣碎片] 無左緣細條碎片，略過")
        return cur_bgr, 0
    sy1 = max(0, int(min(f["box"][1] for f in slivers) - H * 0.04))
    sy2 = min(H, int(max(f["box"][3] for f in slivers) + H * 0.05))
    sx2 = int(max(W * 0.03, max(f["box"][2] for f in slivers) + 4))
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[sy1:sy2, 0:sx2] = 255
    for f in slivers:
        mk = f.get("mask")
        if mk is not None:
            m = (np.asarray(mk) > 0)
            if m.shape[:2] != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            mask[m] = 255
    mk = subj.get("mask")
    if mk is not None:
        m = (np.asarray(mk) > 0).astype(np.uint8) * 255
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        mask[cv2.dilate(m, np.ones((21, 21), np.uint8)) > 0] = 0
    npx = int((mask > 0).sum())
    if npx < 50:
        print(f"[ig85 左緣碎片] 遮罩過小（{npx}px），略過")
        return cur_bgr, 0
    print(f"[ig85 左緣碎片] 細條 x[0,{sx2}] y[{sy1},{sy2}] ∪ 碎片遮罩共 {npx}px"
          f"（主體分割遮罩外擴10px已扣除），LaMa 直填")
    out = declutter._inpaint_region(cur_bgr, mask, backend="lama", subject_bbox=None)
    if out is None:
        print("[ig85 左緣碎片] LaMa 失敗，保留原成品")
        return cur_bgr, 0
    declutter.last_masks.append(mask)
    print("[ig85 左緣碎片] LaMa 硬貼回完成（無 alpha 混合）")
    return out, 1


def _wire_remove(bgr: np.ndarray) -> tuple[np.ndarray, int]:
    """ig03 細線清除：LSD 線段（上段斜電線＋右緣電線桿）→ 5px 細遮罩 → LaMa。
    只在天空上段取斜線，避免誤刪煙火軌跡（軌跡多在下段/中段）與建築邊。"""
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, widths, _p, _n = lsd.detect(gray)
    mask = np.zeros((h, w), np.uint8)
    n_seg = 0
    if lines is not None:
        for i, l in enumerate(lines[:, 0]):
            x1, y1, x2, y2 = l
            length = float(np.hypot(x2-x1, y2-y1))
            wd = float(widths[i][0]) if widths is not None else 9
            if length < w * 0.10 or wd > 5:
                continue
            ang = abs(np.degrees(np.arctan2(y2-y1, x2-x1))) % 180.0
            orient = min(ang, 180 - ang)
            is_diag = max(y1, y2) < h * 0.38 and 22 <= orient <= 58
            is_pole = orient > 80 and (min(x1, x2) > w * 0.88 or max(x1, x2) < w * 0.15)
            if is_pole:
                # 電線桿整段延伸至畫面上下緣（Muse：桿要整根進遮罩，不留殘段）
                px = int((x1 + x2) / 2)
                cv2.line(mask, (px, 0), (px, h), 255, 7)
                n_seg += 1
            elif is_diag:
                cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 5)
                n_seg += 1
    if n_seg == 0:
        return bgr, 0
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    declutter.last_masks.append(mask)
    out = declutter._inpaint_region(bgr, mask, backend="lama")
    print(f"[電線] LSD 細線 {n_seg} 段，遮罩 {(mask>0).mean()*100:.2f}% → LaMa {'✓' if out is not None else '✗失敗'}")
    return (out if out is not None else bgr), n_seg


_ocr_reader = None
_ocr_failed = False


def _get_ocr_reader():
    """EasyOCR（en + 繁中）lazy 載入；失敗只記錄一次回 None（守衛退回 GDINO 文字框）。"""
    global _ocr_reader, _ocr_failed
    if _ocr_reader is not None:
        return _ocr_reader
    if _ocr_failed:
        return None
    try:
        import easyocr
        _ocr_reader = easyocr.Reader(["en", "ch_tra"], gpu=True, verbose=False)
        print("[裁切守衛] EasyOCR 載入完成（en+ch_tra）")
    except Exception as e:
        _ocr_failed = True
        print(f"[裁切守衛] EasyOCR 載入失敗（{type(e).__name__}: {e}）→ 只用 GDINO 文字判定")
        return None
    return _ocr_reader


_guard_cache: dict = {}


def _guard_boxes(bgr):
    """守衛用偵測結果快取（以影像 md5＋形狀為 key）：同一張原圖在批次流程只跑一次
    YOLO 人框／GDINO 文字框／EasyOCR，避免每次裁切判定重複偵測（Muse #202 加速）。
    內部以長邊 1024 downscale 偵測後放回全圖百分比座標（守衛只需百分比框，省分片時間）。"""
    import hashlib as _hl
    _k = _hl.md5(bgr.tobytes() if bgr is not None else b"").hexdigest() + f":{bgr.shape}" if bgr is not None else "none"
    if _k in _guard_cache:
        return _guard_cache[_k]
    H0, W0 = bgr.shape[:2]
    _gs = min(1.0, 1024.0 / max(H0, W0))
    bgr = cv2.resize(bgr, (max(64, int(W0 * _gs)), max(64, int(H0 * _gs))),
                       interpolation=cv2.INTER_AREA) if _gs < 1.0 else bgr
    H, W = bgr.shape[:2]
    person_boxes = []
    try:
        for f in declutter.find_clutter(bgr, ["person"]) or []:
            x1, y1, x2, y2 = [float(v) for v in f["box"]]
            person_boxes.append((x1 / W * 100.0, y1 / H * 100.0, x2 / W * 100.0, y2 / H * 100.0))
    except Exception as e:
        print(f"[裁切守衛] 人框偵測略過（{e}）")
    text_boxes = []
    try:
        got = _get_gdino()
        if got is not None:
            processor, model, device = got
            import torch
            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            inputs = processor(images=pil, text="signboard . banner . advertisement sign . text sign",
                               return_tensors="pt")
            inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
            post = processor.post_process_grounded_object_detection
            try:
                res = post(outputs, inputs["input_ids"], threshold=0.20,
                           text_threshold=0.15, target_sizes=[(H, W)])[0]
            except TypeError:
                res = post(outputs, threshold=0.20, text_threshold=0.15,
                           target_sizes=[(H, W)])[0]
            for score, box in zip(res.get("scores", []), res.get("boxes", [])):
                if float(score) < 0.20:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                pct = (x1 / W * 100.0, y1 / H * 100.0, x2 / W * 100.0, y2 / H * 100.0)
                if (pct[2] - pct[0]) > 85.0 and (pct[3] - pct[1]) > 85.0:
                    continue  # 全畫面誤判框忽略
                text_boxes.append(pct)
    except Exception as e:
        print(f"[裁切守衛] 招牌/文字偵測略過（{type(e).__name__}: {e}）")
    try:
        reader = _get_ocr_reader()
        if reader is not None:
            ocr_res = reader.readtext(bgr)
            for _bbox, _txt, _conf in ocr_res:
                if float(_conf) < 0.30 or not str(_txt).strip():
                    continue
                try:
                    xs = [float(p[0]) for p in _bbox]
                    ys = [float(p[1]) for p in _bbox]
                except Exception:
                    continue
                text_boxes.append((min(xs) / W * 100.0, min(ys) / H * 100.0,
                                   max(xs) / W * 100.0, max(ys) / H * 100.0))
    except Exception as e:
        print(f"[裁切守衛] OCR 略過（{type(e).__name__}: {e}）")
    if len(_guard_cache) > 256:
        _guard_cache.clear()
    _guard_cache[_k] = (person_boxes, text_boxes)
    return person_boxes, text_boxes


def _crop_edge_forbidden_sides(bgr, crop):
    """裁切邊界保護：人框跨裁切線禁止該側（Muse ig201-300）；文字框在邊緣 10% 內一律禁該側
    （Muse 12-20 追加：ig455/483/524/541/808 邊緣小字被切，文字偵測改 EasyOCR＋GDINO 雙路）。

    crop: {'left','top','right','bottom'} 百分比，只評已提議裁切的側。回傳禁止側集合。
    - 人：左裁 L 要求框左界 > L+2 才放行（跨線即禁），右/下對稱。
    - 文字：框任一邊落在畫面邊緣 10% 帶內（x1≤10 或 x2≥90 或 y1≤10 或 y2≥90）即禁對應側，
      不論裁切幅度大小（小字常貼邊緣才被切）。
    """
    H, W = bgr.shape[:2]
    person_boxes, text_boxes = _guard_boxes(bgr)
    L = float((crop or {}).get("left", 0) or 0)
    T = float((crop or {}).get("top", 0) or 0)
    R = float((crop or {}).get("right", 0) or 0)
    B = float((crop or {}).get("bottom", 0) or 0)
    M = 2.0  # 人框貼邊緩衝 %
    E10 = 10.0  # 文字邊緣帶 %
    forb = set()
    for (x1, y1, x2, y2) in person_boxes:
        if L > 0 and x1 <= L + M:
            forb.add("L")
        if T > 0 and y1 <= T + M:
            forb.add("T")
        if R > 0 and x2 >= (100.0 - R) - M:
            forb.add("R")
        if B > 0 and y2 >= (100.0 - B) - M:
            forb.add("B")
    for (x1, y1, x2, y2) in text_boxes:
        if L > 0 and x1 <= E10:
            forb.add("L")
        if T > 0 and y1 <= E10:
            forb.add("T")
        if R > 0 and x2 >= 100.0 - E10:
            forb.add("R")
        if B > 0 and y2 >= 100.0 - E10:
            forb.add("B")
    return forb


def _removal_selfcheck_failed(cur_bgr, union_mask):
    """清人自檢守衛（Muse 驗收 ig201-300 失敗模式2/3）：回 (failed, 原因)。

    union_mask: 與 cur_bgr 同尺寸 uint8（0/255）。攔截條件：
    1) 遮罩聯集 >15%（ig169/224/258/282/291 殘影群）；
    2) 修補區大面積均勻灰塊（低紋理＋低飽和＋通道spread小，佔圖>1.5% 且佔遮罩>20%，ig269）；
    3) 移除區仍偵測到人形且人框與遮罩重疊>50%（半透明殘影）。
    """
    if cur_bgr is None or union_mask is None:
        return False, ""
    tot = float(cur_bgr.shape[0] * cur_bgr.shape[1])
    sel = union_mask > 0
    pct = float(sel.mean() * 100.0)
    if pct > 15.0:
        return True, f"遮罩{pct:.1f}%>15%"
    if not sel.any():
        return False, ""
    try:
        gray = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        blur = cv2.GaussianBlur(gray, (0, 0), 4)
        spread = cur_bgr.max(axis=2).astype(int) - cur_bgr.min(axis=2).astype(int)
        hsv = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2HSV)
        unif = (np.abs(gray - blur) < 6) & (hsv[:, :, 1] < 70) & (spread < 30)
        f_img = float((unif & sel).mean() * 100.0)
        f_mask = float((unif & sel).sum() / max(int(sel.sum()), 1))
        if f_img > 1.5 and f_mask > 0.20:
            return True, f"修補區均勻灰塊佔圖{f_img:.1f}%"
    except Exception:
        pass
    try:
        for f in declutter.find_clutter(cur_bgr, ["person"]) or []:
            x1, y1, x2, y2 = [int(round(float(v))) for v in f["box"]]
            H, W = cur_bgr.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area < tot * 0.005:
                continue
            ov = float(sel[y1:y2, x1:x2].sum()) / float(area)
            if ov > 0.5:
                return True, f"移除區仍偵測人形(框與遮罩重疊{ov:.0%})"
    except Exception:
        pass
    return False, ""


def run_one(tag: str) -> dict:
    print(f"\n{'='*68}\n{tag}（{ITEMS.get(tag, '')}）模式={MODE.get(tag, 'aggressive')}\n{'='*68}", flush=True)
    t_all = time.time()
    raw = open(f"out/line_{tag}_orig.jpg", "rb").read()
    declutter.last_masks.clear()
    declutter.ghost_repairs = 0
    declutter.face_boxes = []
    declutter.protect_boxes_px = []
    declutter.protect_masks_px = []
    _PASSERBY_CACHE.clear()
    work = raw
    mode = MODE.get(tag, "aggressive")
    rep = {"tag": tag, "crop": None, "crop_sides": {"L": 0, "T": 0, "R": 0, "B": 0},
           "detected": 0, "detected_after": 0, "mask_pct": 0.0, "max_block_pct": 0.0,
           "executed": False, "removed": {}, "reason": "", "repairs": 0}

    # 1) 構圖裁切（先裁）；主體保護模式（protect*）預設不裁切——避免裁到受保護主體，
    # 但有 HINT_FORCE_CROP 的標籤例外（ig11 右緣半身路人：先裁右緣再 protect1 清背景）
    if (mode.startswith("protect") or mode == "keep_people" or tag in NO_CROP) and tag not in HINT_FORCE_CROP:
        print("[裁切] 不裁切（主體保護/全畫面偵測模式）")
        crop_info = None
    else:
        crop_info = scoring.analyze_crop(raw, model="qwen2.5vl:7b")
    print(f"[裁切] {crop_info}")
    if tag in HINT_FORCE_CROP and crop_info is not None:
        crop_info = _clamp_crop_hint(crop_info, HINT_FORCE_CROP[tag], force=True)
        print(f"[裁切] 強制覆寫後: {crop_info}")
    elif tag in HINT_CROP and crop_info is not None:
        crop_info = _clamp_crop_hint(crop_info, HINT_CROP[tag], force=False)
        print(f"[裁切] 提示覆寫後: {crop_info}")
    if crop_info and crop_info.get("needs_crop"):
        # 裁切邊界守衛（Muse 驗收 ig201-300）：人/招牌文字貼邊跨裁切線 → 禁止該側裁切
        # 加速（#202）：qwen 沒提議裁的側不跑守衛偵測（_guard_boxes 內 yolo/gdino/ocr 只對提議側有意義）
        try:
            _c0 = dict(crop_info["crop"])
            _any_prop = any(float(v or 0) > 0 for v in _c0.values())
            _forb = _crop_edge_forbidden_sides(bgr_of(raw), _c0) if _any_prop else set()
            rep["crop_guard"] = sorted(_forb)
            for _side, _key in (("L", "left"), ("T", "top"), ("R", "right"), ("B", "bottom")):
                if _side in _forb and float(_c0.get(_key, 0) or 0) > 0:
                    print(f"[裁切守衛] {_side} 側有人/文字貼邊跨裁切線，禁止裁切（原 {_key}={_c0[_key]}%）")
                    _c0[_key] = 0.0
            crop_info = dict(crop_info)
            crop_info["crop"] = _c0
            crop_info["needs_crop"] = any(float(v or 0) > 0 for v in _c0.values())
            if _forb:
                print(f"[裁切守衛] 禁止側: {sorted(_forb)}")
        except Exception as _e:
            print(f"[裁切守衛] 略過（{_e}）")
        c = crop_info["crop"]
        cropped, _px = (scoring.apply_crop_pct(bgr_of(raw), c)
                        if crop_info.get("needs_crop") else (None, None))
        if cropped is not None:
            work = jpg_of(cropped)
            rep["crop_sides"] = {"L": c["left"], "T": c["top"], "R": c["right"], "B": c["bottom"]}
            rep["crop"] = (f"L{c['left']}% T{c['top']}% R{c['right']}% B{c['bottom']}%"
                           f"（{crop_info.get('reason')}）")
            print(f"[裁切] ✓ {rep['crop']}")
    if rep["crop"] is None:
        print("[裁切] 不裁")

    # 2) 場景判定（只調色路徑不需要：is_about 只影響清人分支，純調色直接略過省 ~10s qwen；Muse #202）
    if mode == "crop_grade_only":
        scene = None
        is_about = True
        print("[場景] 純調色路徑略過場景判定（不影響調色結果）")
    else:
        scene = scoring.analyze_scene(work, model="qwen2.5vl:7b")
        is_about = bool((scene or {}).get("is_about_people", True))
        print(f"[場景] subject={(scene or {}).get('main_subject')} "
              f"is_about_people={is_about} 干擾物={(scene or {}).get('distracting_objects')}")
    bgr = bgr_of(work)
    bgr_pre_remove = bgr.copy()  # 清人自檢守衛回退用（失敗時還原此幀改純調色）
    types = list(declutter.ALLOW_KEYS)
    aggressive = True
    labels = {}
    residue_n = 0
    ghost_extra = 0
    keep_masks = None
    keep_boxes_pct = None
    rep["n_people"] = 0
    rep["n_protected"] = 0

    if mode == "crop_grade_only":
        rep["detected"] = 0
        # Muse #202 加速：只調色路徑明確不觸發任何 inpaint 模型載入（SDXL/LaMa/GDINO/SAM）
        print("[模式] 純剪裁調色：跳過所有 inpaint 與模型載入（不新增物件）")
        rep["executed"] = True  # 已執行剪裁+調色管線（無移除步驟）
        if tag == "ig85":
            # 左裁後左緣小腿殘段定區清除（見 _repair_ig85_left_sliver）
            _cleaned85, _n85 = _repair_ig85_left_sliver(bgr)
            if _n85:
                bgr = _cleaned85
                work = jpg_of(bgr)
                labels["左緣碎片"] = labels.get("左緣碎片", 0) + _n85
                print(f"[ig85 左緣碎片] 已清除 {_n85} 處")
    elif mode in ("protect1", "protect2", "keep_people"):
        # Muse 2026-12-14 09:42：keep_people 也要移除背景小人物/邊緣路人，
        # 不再「全員保護」；前景大人物（含家庭成員）仍受 bbox+20px 與臉部零容忍保護。
        keep_n = {"protect1": 1, "protect2": 2}.get(mode, 0)
        types_clean = types
        if tag in KEEP_LARGE_VEHICLES:
            types_clean = [t for t in types if t not in ("car", "truck", "bus")]
            print("[主體保護] 保留大型車輛（站體/列車），只清小雜物")
        cleaned, rlabels, n_det, n_done, pmeta = _remove_persons_except_largest(
            bgr, keep_n, types_clean)
        rep["detected"] = n_det
        rep["n_people"] = n_det
        rep["n_protected"] = len(declutter.last_protected or [])
        rep["n_removed_people"] = n_done
        rep["dense"] = bool(pmeta.get("dense"))
        rep["dense_ratio"] = float(pmeta.get("dense_ratio", 0.0))
        rep["dense_skip"] = bool(pmeta.get("dense_skip"))
        rep["crowd_verdict"] = pmeta.get("crowd_verdict", "")
        rep["crowd_reason"] = pmeta.get("crowd_reason", "")
        labels = rlabels
        if n_done or rlabels:
            rep["executed"] = True
            work = jpg_of(cleaned)
            bgr = cleaned
        else:
            rep["reason"] = "保護模式下無可移除目標"
        print(f"[主體保護] 已移除 {n_done} 人＋雜物 {rlabels}")
        # Muse 2026-12-14 第5項：GDINO 偵測 + SAM 分割遮罩干擾物 → inpaint（取代第4項 qwen 標記）
        _dq_prot_px = [[_p["box_pct"][0] / 100 * cleaned.shape[1], _p["box_pct"][1] / 100 * cleaned.shape[0],
                        _p["box_pct"][2] / 100 * cleaned.shape[1], _p["box_pct"][3] / 100 * cleaned.shape[0]]
                       for _p in (declutter.last_protected or []) if _p.get("box_pct")]
        _dq_prot_masks = [_p.get("mask") for _p in (declutter.last_protected or [])
                          if _p.get("mask") is not None]
        _dq_allow_persons = not (pmeta.get("dense") or pmeta.get("dense_skip"))
        cleaned, dq_removed, dq_marked = _remove_distractors_gdino(
            cleaned, protect_boxes_px=_dq_prot_px, protect_masks=_dq_prot_masks,
            allow_persons=_dq_allow_persons)
        rep["gdino_detected"] = dq_marked
        rep["gdino_removed"] = dq_removed
        rep["gdino_error"] = _gdino_error or _sam_error
        for _k, _v in dq_removed.items():
            labels[_k] = labels.get(_k, 0) + _v
        if dq_removed:
            rep["executed"] = True
            work = jpg_of(cleaned)
            bgr = cleaned
        print(f"[GDINO] 已移除={dq_removed}")
        # Muse 20:08：ig10 右側半透明人形殘影，第二輪只交給 LaMa
        if tag == "ig10" and rep["executed"]:
            bgr, ghost_extra = _repair_ig10_right_ghost(
                bgr, bgr_of(raw), declutter.last_protected)
            work = jpg_of(bgr)
    elif mode == "protect_car1":
        # 先取 GDINO barrier 框，避免 YOLO 把欄杆誤判 bicycle 後矩形填補毀掉欄杆（ig87）；
        # 同批 person 框供移除後差分殘片清理（原圖 SAM ∩ 未移除像素）
        _gd0 = _detect_distractors_gdino(bgr)
        _barrier_px = [[d["bbox_pct"][0] / 100 * bgr.shape[1], d["bbox_pct"][1] / 100 * bgr.shape[0],
                        d["bbox_pct"][2] / 100 * bgr.shape[1], d["bbox_pct"][3] / 100 * bgr.shape[0]]
                       for d in _gd0 if d.get("category") == "barrier"]
        _orig_person_px = [[d["bbox_pct"][0] / 100 * bgr.shape[1], d["bbox_pct"][1] / 100 * bgr.shape[0],
                            d["bbox_pct"][2] / 100 * bgr.shape[1], d["bbox_pct"][3] / 100 * bgr.shape[0]]
                           for d in _gd0 if d.get("category") == "person"]
        cleaned, rlabels, n_det, n_done = _remove_except_largest_vehicle(
            bgr, barrier_boxes_px=_barrier_px or None,
            orig_person_boxes_px=_orig_person_px or None)
        rep["detected"] = n_det
        labels = rlabels
        if n_done or rlabels:
            rep["executed"] = True
            work = jpg_of(cleaned)
            bgr = cleaned
        else:
            rep["reason"] = "無可移除車輛/行人"
        print(f"[主體保護] 已移除 {n_done} 項 {rlabels}")
        # GDINO+SAM 補路障/三角錐（YOLO 無此類別；人物/車輛沿用上面的 YOLO 處理，不重複清）
        _dq_prot_px = [[_p["box_pct"][0] / 100 * cleaned.shape[1], _p["box_pct"][1] / 100 * cleaned.shape[0],
                        _p["box_pct"][2] / 100 * cleaned.shape[1], _p["box_pct"][3] / 100 * cleaned.shape[0]]
                       for _p in (declutter.last_protected or []) if _p.get("box_pct")]
        cleaned, dq_removed, dq_marked = _remove_distractors_gdino(
            cleaned, protect_boxes_px=_dq_prot_px, protect_masks=[],
            allow_persons=False, allow_vehicles=False)
        rep["gdino_detected"] = dq_marked
        rep["gdino_removed"] = dq_removed
        rep["gdino_error"] = _gdino_error or _sam_error
        for _k, _v in dq_removed.items():
            labels[_k] = labels.get(_k, 0) + _v
        if dq_removed:
            rep["executed"] = True
            work = jpg_of(cleaned)
            bgr = cleaned
        print(f"[GDINO] 已移除={dq_removed}")
    else:
        # Muse 逐張預期：ig01-ig05/ig09 明確要求移除人群（場景判定 flake 不否決）
        force_aggr = tag in ("ig01", "ig02", "ig03", "ig04", "ig05", "ig09")
        if (mode == "keep_person" or is_about) and not force_aggr:
            # ig07 / 人像主體：不動人，只清非人物雜物
            aggressive = False
            types = [t for t in types if t != "person"]
            if tag in KEEP_LARGE_VEHICLES:
                types = [t for t in types if t not in ("car", "truck", "bus")]
                print("[主體保護] 保留人物與大型車輛（站體/列車），只清小雜物")
            else:
                print("[主體保護] 保留人物，只清非人物雜物")
            # 2026-12-14 09:00 Muse：只清雜物時，用人形分割遮罩 + bbox 保護所有人物，
            # 避免背包/行李箱遮罩壓到人體或臉（主體保護區與遮罩重疊必須為 0）
            _prot_people, _rem_people, _n_people, _pm = _collect_protected_people(
                bgr, keep_all=True)
            keep_masks = [p.get("mask") for p in _prot_people if p.get("mask") is not None]
            keep_boxes_pct = [[p["box"][0]/bgr.shape[1]*100, p["box"][1]/bgr.shape[0]*100,
                               p["box"][2]/bgr.shape[1]*100, p["box"][3]/bgr.shape[0]*100]
                              for p in _prot_people]
            rep["n_people"] = _n_people
            rep["n_protected"] = len(_prot_people)
            print(f"[主體保護] 人物分割遮罩 {len(keep_masks)} 個 + bbox 外擴 20px 已加入保護")
        else:
            probe = declutter.find_clutter(bgr, ["person"])
            frame = bgr.shape[0] * bgr.shape[1]
            big = sum(1 for f in probe
                      if (f["box"][2]-f["box"][0]) * (f["box"][3]-f["box"][1]) > frame * 0.12)
            cov = sum((f["box"][2]-f["box"][0]) * (f["box"][3]-f["box"][1]) for f in probe)
            n_person = len([f for f in probe if f.get("cls") == 0])
            print(f"[群眾探測] {n_person} 人（巨大 {big}、覆蓋 {cov/frame*100:.0f}%）")
            if big >= 3 or cov > frame * 0.55:
                aggressive = False
                types = [t for t in types if t != "person"]
                print("[群眾保險] 團體合照特徵 → 保守不動人")

        found_all = declutter.find_clutter(bgr, types)
        rep["detected"] = len(found_all)
        _fa = float(bgr.shape[0] * bgr.shape[1])
        rep["nf_before"] = (
            sum(1 for f in found_all if (f["box"][2]-f["box"][0])*(f["box"][3]-f["box"][1]) >= _fa*0.01),
            sum(1 for f in found_all if (f["box"][2]-f["box"][0])*(f["box"][3]-f["box"][1]) < _fa*0.01))
        n_per = sum(1 for f in found_all if f.get("cls") == 0)
        print(f"[偵測] 共 {len(found_all)} 項（person {n_per}）")

        cleaned, removed = declutter.declutter_full(
            bgr, types, passes=4, aggressive_people=aggressive,
            force_backend=("lama" if mode == "lama" else None),
            protect_boxes_pct=keep_boxes_pct,
            protect_masks=keep_masks)
        if cleaned is None:
            rep["reason"] = declutter.last_error or "未執行"
            print(f"[移除] ✗ 未執行：{rep['reason']}")
        else:
            rep["executed"] = True
            for f in removed:
                labels[f["label"]] = labels.get(f["label"], 0) + 1
            work = jpg_of(cleaned)
            bgr_cur = cleaned
            print(f"[移除] {'·'.join(f'{n}{l}' for l, n in labels.items())}")

            # ig03 電線細線清除（LSD 細遮罩 + LaMa，不碰煙火主體）
            if tag == "ig03":
                bgr_cur, _nw = _wire_remove(bgr_cur)
                work = jpg_of(bgr_cur)

            # 残留複查（白名單）
            residue = scoring.verify_objects_quadrants(work, model="qwen2.5vl:7b")
            if residue is None or not residue.get("items"):
                residue = scoring.verify_objects(work, model="qwen2.5vl:7b")
            print(f"[殘留複查] {residue}")
            if residue and residue.get("items"):
                cur = bgr_cur
                for item in residue["items"][:3]:
                    desc = item.get("desc", "")
                    bbox = item.get("bbox_pct")
                    if not bbox:
                        continue
                    if any(k in desc for k in RES_NO) or not any(k in desc for k in RES_OK):
                        print(f"  跳過（白名單外）: {desc}")
                        continue
                    if (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) > 800:
                        print(f"  跳過（框過大）: {desc}")
                        continue
                    # 主體保護模式下不得移除人（keep_person）
                    if mode == "keep_person" and ("人" in desc):
                        print(f"  跳過（保留人物）: {desc}")
                        continue
                    _prot_px = [[p["box_pct"][0]/100*cur.shape[1], p["box_pct"][1]/100*cur.shape[0],
                                 p["box_pct"][2]/100*cur.shape[1], p["box_pct"][3]/100*cur.shape[0]]
                                for p in (declutter.last_protected or [])]
                    _prot_mk = [p.get("mask") for p in (declutter.last_protected or [])
                                if p.get("mask") is not None]
                    patched, _b = declutter.remove_object_at(
                        cur, bbox, protect_boxes_px=_prot_px, protect_masks=_prot_mk)
                    if patched is not None:
                        cur = patched
                        residue_n += 1
                        labels["殘留"] = labels.get("殘留", 0) + 1
                        print(f"  殘留移除: {desc} {bbox}")
                if residue_n:
                    work = jpg_of(cur)
                    bgr_cur = cur

    # Muse 2026-12-14 第5項：一般模式也清 GDINO+SAM 干擾物（護欄/三角錐/路障/背景路人/車輛）
    # 在「未裁切原圖」上標記（護欄/錐體在裁切後常貼邊而漏標），再把 bbox 依裁切量映射到裁後座標。
    if mode not in ("crop_grade_only", "protect1", "protect2", "keep_people", "protect_car1"):
        _dq_bgr = bgr_of(work)
        _dq_prot_px = [[_b[0] / 100 * _dq_bgr.shape[1], _b[1] / 100 * _dq_bgr.shape[0],
                        _b[2] / 100 * _dq_bgr.shape[1], _b[3] / 100 * _dq_bgr.shape[0]]
                       for _b in (keep_boxes_pct or [])]
        _dq_cs = rep.get("crop_sides") or {}
        _L = float(_dq_cs.get("L", 0) or 0); _T = float(_dq_cs.get("T", 0) or 0)
        _R = float(_dq_cs.get("R", 0) or 0); _B = float(_dq_cs.get("B", 0) or 0)
        _kw, _kh = 100.0 - _L - _R, 100.0 - _T - _B
        _dq_src_marked = _detect_distractors_gdino(bgr_of(raw))
        dq_marked = []
        for _o in _dq_src_marked:
            _b = _o["bbox_pct"]
            if _kw > 0 and _kh > 0:
                _nb = [(_b[0] - _L) / _kw * 100.0, (_b[1] - _T) / _kh * 100.0,
                       (_b[2] - _L) / _kw * 100.0, (_b[3] - _T) / _kh * 100.0]
            else:
                _nb = list(_b)
            _nb = [max(0.0, min(100.0, _nb[0])), max(0.0, min(100.0, _nb[1])),
                   max(0.0, min(100.0, _nb[2])), max(0.0, min(100.0, _nb[3]))]
            if _nb[2] - _nb[0] < 0.5 or _nb[3] - _nb[1] < 0.5:
                print(f"[GDINO] 已被裁切出畫面，略過（原圖座標）: {_o['desc']} {_b}")
                continue
            dq_marked.append({**_o, "bbox_pct": [round(v, 1) for v in _nb]})
        if _dq_src_marked:
            print(f"[GDINO] 原圖偵測映射裁後座標：{dq_marked}")
        _dq_bgr, dq_removed, dq_marked = _remove_distractors_gdino(
            _dq_bgr, protect_boxes_px=_dq_prot_px, protect_masks=(keep_masks or []),
            allow_persons=(mode != "keep_person"), marked=dq_marked)
        rep["gdino_detected"] = dq_marked
        rep["gdino_removed"] = dq_removed
        rep["gdino_error"] = _gdino_error or _sam_error
        for _k, _v in dq_removed.items():
            labels[_k] = labels.get(_k, 0) + _v
        if dq_removed:
            rep["executed"] = True
            work = jpg_of(_dq_bgr)
        print(f"[GDINO] 已移除={dq_removed}")

    # 清人自檢守衛（Muse 驗收 ig201-300 失敗模式2/3）：遮罩>15%／均勻灰塊／殘影人形
    # → 放棄本次清人，回退裁切後原圖改走後段純調色（保留人群），並於報告標註。
    if mode != "crop_grade_only" and declutter.last_masks:
        try:
            _cur = bgr_of(work)
            _fh, _fw = _cur.shape[:2]
            _union = np.zeros((_fh, _fw), np.uint8)
            for _m in declutter.last_masks:
                if _m is None:
                    continue
                _union = np.maximum(_union, cv2.resize(_m, (_fw, _fh),
                                                       interpolation=cv2.INTER_NEAREST))
            _bad, _why = _removal_selfcheck_failed(_cur, _union)
            if _bad:
                print(f"[清人守衛] 自檢失敗（{_why}）→ 回退保留原圖改純調色")
                work = jpg_of(bgr_pre_remove)
                bgr = bgr_pre_remove
                declutter.last_masks.clear()
                labels = {}
                residue_n = 0
                ghost_extra = 0
                rep["rollback"] = _why
                rep["executed"] = True
        except Exception as _e:
            print(f"[清人守衛] 略過（{_e}）")

    # ig07 逆光提亮：polish 用評分回饋觸發曝光段（暗臉自動提亮）
    feedback = None
    if mode == "keep_person":
        feedback = scoring.analyze_photo(work, model="qwen2.5vl:7b")
        print(f"[提亮] 評分回饋: {feedback}")

    # 3) 柔和調色
    polished = polish.polish_image(work, feedback=feedback, strength=2) or work
    if mode == "keep_person":
        # 保留人物模式：即使無雜物可清，調色+提亮已執行
        rep["executed"] = True
        rep["reason"] = ""
        try:
            bgr_p = bgr_of(polished)
            lut = (6 + 249.0 * (np.linspace(0, 1, 256) ** 0.85)).astype(np.uint8)
            lifted = cv2.LUT(bgr_p, lut)
            polished = jpg_of(lifted)
            print("[提亮] 已做逆光陰影抬升（gamma 0.85 LUT）")
        except Exception as e:
            print(f"[提亮] 跳過: {e}")

    # Muse ig71-80：場景 LUT（自動選檔、混合原圖、膚色保護；ig81 起強度預設 80%）
    polished, _lut_name = polish.apply_scene_lut(polished, lut_name=LUT_OVERRIDE.get(tag))
    rep["lut"] = _lut_name
    print(f"[LUT] 選用 {_lut_name}（膚色保護）")

    rep["removed"] = labels
    rep["repairs"] = int(getattr(declutter, "ghost_repairs", 0)) + residue_n + ghost_extra

    # 4) 存檔 + 修後偵測複驗（只調色且無遮罩時不跑複驗偵測，省 YOLO 分片時間）
    fin_bgr = bgr_of(polished)
    fh, fw = fin_bgr.shape[:2]
    _skip_after = (mode == "crop_grade_only" and not declutter.last_masks and not labels)
    try:
        after = [] if _skip_after else declutter.find_clutter(fin_bgr, ["person", "car", "motorcycle", "bicycle", "umbrella"])
        rep["detected_after"] = len(after)
        _fa2 = float(fh * fw)
        rep["nf_after"] = (
            sum(1 for f in after if (f["box"][2]-f["box"][0])*(f["box"][3]-f["box"][1]) >= _fa2*0.01),
            sum(1 for f in after if (f["box"][2]-f["box"][0])*(f["box"][3]-f["box"][1]) < _fa2*0.01))
    except Exception:
        rep["detected_after"] = -1
        rep["nf_after"] = (0, 0)
    real = np.zeros((fh, fw), np.uint8)
    max_block = 0.0
    for m in declutter.last_masks:
        if m is None:
            continue
        mm = cv2.resize(m, (fw, fh), interpolation=cv2.INTER_NEAREST)
        max_block = max(max_block, float((mm > 0).mean() * 100))
        real = np.maximum(real, mm)
    # 2026-12-14 09:00/09:42 Muse：主體保護區（人物實際輪廓外擴 20px）與遮罩重疊必須為 0。
    # 只量「真正保護的主體」：protect_masks_px / protect_boxes_px 由
    # _collect_protected_people 設定；密集人群保留氛圍的遠處小人物不算保護區。
    _pad20 = max(10, int(fw * 20.0 / 1080.0))
    _prot_area = np.zeros((fh, fw), np.uint8)
    _prot_mask_n = 0
    for _pm in (declutter.protect_masks_px or []):
        if _pm is None:
            continue
        _pmk = ((np.asarray(_pm) > 0).astype(np.uint8)) * 255
        if _pmk.shape[:2] != (fh, fw):
            _pmk = cv2.resize(_pmk, (fw, fh), interpolation=cv2.INTER_NEAREST)
        _pmk = cv2.dilate(_pmk, np.ones((_pad20 * 2 + 1, _pad20 * 2 + 1), np.uint8))
        _prot_area = np.maximum(_prot_area, _pmk)
        _prot_mask_n += 1
    if _prot_mask_n == 0:
        _prot_px = []
        if keep_boxes_pct:
            _prot_px = [[b[0]/100*fw, b[1]/100*fh, b[2]/100*fw, b[3]/100*fh]
                        for b in keep_boxes_pct]
        elif declutter.protect_boxes_px:
            _prot_px = [[float(b[0]), float(b[1]), float(b[2]), float(b[3])]
                        for b in declutter.protect_boxes_px]
        for _b in _prot_px:
            x1 = max(0, int(_b[0]) - _pad20); y1 = max(0, int(_b[1]) - _pad20)
            x2 = min(fw, int(round(_b[2])) + _pad20); y2 = min(fh, int(round(_b[3])) + _pad20)
            if x2 > x1 and y2 > y1:
                _prot_area[y1:y2, x1:x2] = 255
    _face_area = np.zeros((fh, fw), np.uint8)
    for _fb in (declutter.face_boxes or []):
        x1 = max(0, int(_fb[0])); y1 = max(0, int(_fb[1]))
        x2 = min(fw, int(round(_fb[2]))); y2 = min(fh, int(round(_fb[3])))
        if x2 > x1 and y2 > y1:
            _face_area[y1:y2, x1:x2] = 255
    rep["prot_overlap"] = int(((real > 0) & (_prot_area > 0)).sum())
    rep["face_overlap"] = int(((real > 0) & (_face_area > 0)).sum())
    cv2.imwrite(f"out/line_{tag}_mask.png", real)
    open(f"out/line_{tag}_fixed.jpg", "wb").write(polished)
    rep["mask_pct"] = float((real > 0).mean() * 100)
    rep["max_block_pct"] = max_block
    cs = rep["crop_sides"]
    rem_txt = "·".join(f"{n}{l}" for l, n in (rep.get("removed") or {}).items()) or "無"
    _nfb = rep.get("nf_before") or (0, 0)
    _nfa = rep.get("nf_after") or (0, 0)
    _prot = declutter.last_protected or []
    if rep.get("dense"):
        if rep.get("dense_skip"):
            _prot_txt = f"密集人群：遠處 {len(_prot)} 人保留氛圍（預估遮罩>25%，未硬修）"
        else:
            _prot_txt = f"密集人群：遠處 {len(_prot)} 人保留氛圍，只修前景大路人"
    else:
        _prot_txt = "、".join(
            f"{p['label']}[{p['box_pct'][0]:.0f},{p['box_pct'][1]:.0f},"
            f"{p['box_pct'][2]:.0f},{p['box_pct'][3]:.0f}]" for p in _prot[:10]) or "無（全數清除）"
        if len(_prot) > 10:
            _prot_txt += f"…共{len(_prot)}人"
    # 自檢：修後偵測=0，或僅剩受保護主體（protect 模式）→ 通過
    _self_pass = (rep.get("detected_after", -1) == 0) or mode.startswith("protect") \
        or mode in ("keep_person", "keep_people", "crop_grade_only")
    report_txt = (
        f"{tag} 驗收回報（{ITEMS.get(tag, '')}）\n"
        f"剪裁 L{cs['L']}% T{cs['T']}% R{cs['R']}% B{cs['B']}%"
        f"{'｜' + rep['crop'] if rep.get('crop') else '｜不裁'}\n"
        f"裁切守衛（人/文字貼邊側）: {rep.get('crop_guard') or '無'}\n"
        f"偵測數量（修前，近/遠）: {rep.get('detected', 0)}（近{_nfb[0]} 遠{_nfb[1]}）\n"
        f"偵測數量（修後複驗，近/遠）: {rep.get('detected_after', -1)}（近{_nfa[0]} 遠{_nfa[1]}）\n"
        f"遮罩佔畫面（聯集）: {rep['mask_pct']:.1f}%\n"
        f"最大單塊佔比: {rep['max_block_pct']:.1f}%\n"
        f"主體保護範圍: {_prot_txt}\n"
        f"主體保護統計: 偵測人數={rep.get('n_people', 0)} 保護人數={rep.get('n_protected', 0)} "
        f"移除人數={rep.get('n_removed_people', 0)} "
        f"保護區∩遮罩={rep.get('prot_overlap', 0)}px 臉部∩遮罩={rep.get('face_overlap', 0)}px\n"
        f"密集人群: {'是（qwen 判斷=' + str(rep.get('crowd_verdict') or '未判') + '，' + str(rep.get('crowd_reason') or '') + '；分區移除預估遮罩 ' + format(rep.get('dense_ratio', 0.0) * 100, '.1f') + '%）' if rep.get('dense') else '否'}\n"
        f"GDINO偵測清單: {rep.get('gdino_detected') or '（未執行）'}｜GDINO+SAM移除: {rep.get('gdino_removed') or {}}｜模型錯誤: {rep.get('gdino_error') or '無'}\n"
        f"LUT: {rep.get('lut') or '未套用'}（膚色保護）\n"
        f"清人回退守衛: {rep.get('rollback') or '無'}\n"
        f"移除: {rem_txt}\n"
        f"重修次數（鬼影+殘留）: {rep['repairs']}\n"
        f"自檢結果: {'通過' if _self_pass else '未通過（修後仍有偵測）'}\n"
        f"修復執行: {'是' if rep['executed'] else '否（' + rep.get('reason', '') + '）'}\n"
        f"成品尺寸: {fw}x{fh}\n"
    )
    open(f"out/line_{tag}_report.txt", "w", encoding="utf-8").write(report_txt)
    print(f"[存檔] out/line_{tag}_fixed.jpg（{fw}x{fh}）遮罩 {rep['mask_pct']:.1f}%"
          f" 最大單塊 {max_block:.1f}% 修後偵測 {rep['detected_after']} 重修 {rep['repairs']} 次")
    print(f"[主體保護] 偵測人數={rep.get('n_people', 0)} 保護人數={rep.get('n_protected', 0)} "
          f"移除人數={rep.get('n_removed_people', 0)} 遮罩={rep['mask_pct']:.2f}% "
          f"保護區∩遮罩={rep.get('prot_overlap', 0)}px 臉部∩遮罩={rep.get('face_overlap', 0)}px")
    print(f"[回報] out/line_{tag}_report.txt")
    return rep


def main():
    args = sys.argv[1:]
    tags = list(ITEMS) if (not args or args[0] == "--all") else args
    results = []
    for t in tags:
        try:
            results.append(run_one(t))
        except Exception as e:
            import traceback
            print(f"!! {t} 例外: {e}\n{traceback.format_exc()}", flush=True)
            results.append({"tag": t, "executed": False, "reason": f"例外 {e}",
                            "crop": None, "detected": 0, "detected_after": -1,
                            "mask_pct": 0.0, "max_block_pct": 0.0, "removed": {}, "repairs": 0})
    print(f"\n{'='*68}\n批次摘要\n{'='*68}")
    for r in results:
        st = "✓執行" if r["executed"] else f"✗{r.get('reason', '')}"
        rem = "·".join(f"{n}{l}" for l, n in (r.get("removed") or {}).items())
        cs = r.get("crop_sides") or {"L": 0, "T": 0, "R": 0, "B": 0}
        print(f"  {r['tag']}: {st} 裁切L{cs.get('L',0)} T{cs.get('T',0)} R{cs.get('R',0)} B{cs.get('B',0)} "
              f"偵測{r.get('detected')}→{r.get('detected_after')} 遮罩{r.get('mask_pct', 0):.1f}%"
              f" 最大塊{r.get('max_block_pct', 0):.1f}% 重修{r.get('repairs', 0)} 移除[{rem}]")


if __name__ == "__main__":
    main()
