import csv
import os
import pulp
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List


# FastAPIの準備（これでこのPythonがWebサーバーになります）
app = FastAPI()


# ==========================================
# 0. FlutterFlowから送られてくるデータの形を定義
# ==========================================
class MenuRequest(BaseModel):
    categories: List[str]  # ["主食", "主菜"] のようなリスト
    num_people: int       # 人数
    num_meals: int        # 食数
    target_budget: float   # 予算以内の上限金額


# ==========================================
# 1. 食材価格マスタCSVの読み込み
# ==========================================
def load_ingredients_prices(filename="ingredients_prices.csv"):
    g_prices = {}
    if not os.path.exists(filename):
        return {}
    with open(filename, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        if not headers: return {}
        price_col = next((h for h in headers if "価格" in h or "円" in h or "price" in h), headers[1])
        for row in reader:
            if not row[headers[0]]: continue
            name = row[headers[0]].strip()
            try: g_prices[name] = float(row[price_col])
            except: continue
    return g_prices


# ==========================================
# 2. レシピCSVの読み込み・コスト計算
# ==========================================
def load_recipes_from_uploaded_csv(g_prices, filename="recipes.csv", target_categories=[]):
    recipes = {}
    if not os.path.exists(filename):
        return {}
    with open(filename, mode="r", encoding="utf-8-sig") as f:
        lines = f.readlines()
        start_idx = next((idx for idx, line in enumerate(lines) if "料理名" in line or "分類" in line), 0)
        reader = csv.reader(lines[start_idx:])
        headers = next(reader)
        try:
            name_idx, cat_idx = headers.index("料理名"), headers.index("分類")
            cal_idx, prot_idx = headers.index("カロリー"), headers.index("タンパク質(g)")
        except ValueError:
            return {}


        for row in reader:
            if not row or len(row) <= max(name_idx, cat_idx, cal_idx, prot_idx): continue
            name, category = row[name_idx].strip(), row[cat_idx].strip()
            if not name or category not in target_categories: continue
            try:
                calories = float(row[cal_idx]) if row[cal_idx] else 0.0
                protein = float(row[prot_idx]) if row[prot_idx] else 0.0
            except:
                calories, protein = 0.0, 0.0


            start_ing_idx = 16
            for idx_col in range(11, len(row)):
                val = row[idx_col].strip()
                if val and not val.replace('.', '', 1).isdigit() and "," not in val:
                    start_ing_idx = idx_col
                    break


            cost = 0.0
            has_ingredients = False
            for i in range(start_ing_idx, len(row) - 1, 2):
                ing_name, g_str = row[i].strip(), row[i + 1].strip()
                if not ing_name or not g_str: continue
                has_ingredients = True
                try:
                    cleaned_g = "".join([c for c in g_str if c.isdigit() or c == '.'])
                    g = float(cleaned_g) if cleaned_g else 1.0
                    cost += g * g_prices.get(ing_name, 1.2)
                except:
                    cost += 3.0
            
            if not has_ingredients or cost == 0:
                cost = 150.0 if category == "主菜" else (80.0 if category == "主食" else 50.0)


            recipes[name] = {"category": category, "calories": calories, "protein": protein, "cost": round(cost, 1)}
    return recipes


# ==========================================
# 3. 最適化モデルを解くコア関数
# ==========================================
def solve_menu_optimization(recipes, target_categories, target_budget, num_people, num_meals, banned_combinations=[]):
    prob = pulp.LpProblem("Fixed_Meal_Sets", pulp.LpMaximize)
    recipe_sets = pulp.LpVariable.dicts("MenuSets", recipes.keys(), lowBound=0, cat="Integer")
    total_cost = pulp.lpSum([recipe_sets[name] * (recipes[name]["cost"] * num_people) for name in recipes.keys()])
    prob += total_cost
    prob += total_cost <= target_budget


    for cat in target_categories:
        prob += pulp.lpSum([recipe_sets[name] for name in recipes.keys() if recipes[name]["category"] == cat]) == num_meals


    for name in recipes.keys():
        prob += recipe_sets[name] <= 2


    for banned in banned_combinations:
        prob += pulp.lpSum([recipe_sets[name] * banned.get(name, 0) for name in recipes.keys()]) <= sum(banned.values()) - 1


    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[prob.status] in ["Optimal", "Not Solved"]:
        result_sets = {name: int(recipe_sets[name].varValue or 0) for name in recipes.keys()}
        return result_sets, pulp.value(total_cost)
    return None, None


# ==========================================
# 🚀 4. ここがインターネット受付窓口 (APIエンドポイント)
# ==========================================
@app.post("/generate-menu")
def generate_menu(request: MenuRequest):
    # ファイル名設定（なければ代替ファイルを探す）
    recipe_file = "recipes.csv"
    if not os.path.exists(recipe_file) and os.path.exists("recipes.csv - シート1 (1).csv"):
        recipe_file = "recipes.csv - シート1 (1).csv"


    g_prices = load_ingredients_prices("ingredients_prices.csv")
    recipes = load_recipes_from_uploaded_csv(g_prices, recipe_file, request.categories)


    if not recipes:
        raise HTTPException(status_code=400, detail="CSVファイルの読み込みに失敗したか、データがありません。")


    # ジャンル存在チェック
    for cat in request.categories:
        if not any(d["category"] == cat for d in recipes.values()):
            raise HTTPException(status_code=400, detail=f"CSV内に「{cat}」の料理がありません。")


    banned_combinations = []
    patterns = []


    # 3パターン作成してリストに詰め込む
    for rank in range(1, 4):
        sets, final_cost = solve_menu_optimization(
            recipes, request.categories, request.target_budget, request.num_people, request.num_meals, banned_combinations
        )
        if not sets or final_cost is None or final_cost == 0:
            break
        banned_combinations.append(sets)


        # 1食ずつのセットに並び替える
        category_pools = {cat: [] for cat in request.categories}
        for name, count in sets.items():
            if count > 0:
                for _ in range(count):
                    category_pools[recipes[name]['category']].append(name)


        meals_list = []
        for meal_idx in range(request.num_meals):
            dishes = []
            meal_raw_cost = 0
            for cat in request.categories:
                r_name = category_pools[cat][meal_idx]
                dishes.append({
                    "category": cat,
                    "name": r_name,
                    "cost_per_person": recipes[r_name]['cost']
                })
                meal_raw_cost += recipes[r_name]['cost']
            
            meals_list.append({
                "meal_number": meal_idx + 1,
                "dishes": dishes,
                "meal_total_cost_for_all": round(meal_raw_cost * request.num_people, 1)
            })


        patterns.append({
            "pattern_rank": rank,
            "total_cost": round(final_cost, 1),
            "remaining_budget": round(request.target_budget - final_cost, 1),
            "meals": meals_list
        })


    if not patterns:
        raise HTTPException(status_code=400, detail="条件に合う献立が見つかりませんでした。予算を増やすか条件を緩めてください。")


    # FlutterFlowが読み取りやすい綺麗な「JSONデータ」として返却します
    return {"status": "success", "patterns": patterns}