import numpy as np
import bisect
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.decomposition import PCA
import seaborn as sns
import re
import glob


class ZScoreCalculator:
    def __init__(self, 
                 dir_list, 
                 output_path,
                 auto_collect_stim_order=True,
                 auto_collect_ttl=True,
                 base_sec=2,
                 after_sec=8,
                 stim_offset_sec=1,
                 stim_list_computing=["tailpinch", "2MT", "quinine", "whitenoise100db"],
                 analysis_type="control",
                 use_denoised="False",
                 statistical_plot=False
    ):
        
        self.dir_list = dir_list
        self.output_path = output_path
        os.makedirs(self.output_path, exist_ok=True)
        self.stim_name_map = {
            "Sound_whitenoise70db_r20_iti60" : "whitenoise70db",
            "Sound_whitenoise100db_r20_iti60" : "whitenoise100db",
            "manual_ttl_r20_iti60s" : "tailpinch",
            "odor_A_r20_o3_iti60s" : "2MT",
            "liquid2_r20_iti60s" : "sucrose",
            "quinine_r20_iti60s" : "quinine",
        }
        
        self.stim_list_computing = stim_list_computing
        self.rec = 20
        self.fps = 15
        self.base_sec = base_sec
        self.after_sec = after_sec
        self.stim_offset_sec = stim_offset_sec
        self.auto_collect_stim_order = auto_collect_stim_order
        self.auto_collect_ttl = auto_collect_ttl
        self.analysis_type = analysis_type
        self.use_denoised = use_denoised
        self.statistical_plot = statistical_plot

    def read_stimuli_frame_list(self, file_name):
        # 数列を格納するためのリストを初期化
        stimuli_frame_list = []

        try:
            # ファイルを開いて一行ずつ読み込む
            with open(file_name, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            # ファイルの各行をチェック
            for i, line in enumerate(lines):
                # 'stimuli_frame_list' という文字列が含まれているか確認
                if 'stimuli_frame_list' in line:
                    # もし見つかったら、その次の行を取得 (ファイルの終端でないことを確認)
                    if i + 1 < len(lines):
                        # 次の行（数列の行）を取得し、前後の空白を削除
                        numbers_line = lines[i+1].strip()
                        
                        # カンマ(,)で文字列を分割し、各要素を整数(int)に変換してリストに格納
                        stimuli_frame_list = [int(num) for num in numbers_line.split(',') if num.strip().isdigit()]
                        
                        # 目的のリストが取得できたのでループを終了
                        break

            # 結果のリストを出力
            #print(f"各刺激のフレーム: {stimuli_frame_list}")
            return stimuli_frame_list

        except FileNotFoundError:
            print(f"エラー: ファイル '{file_name}' が見つかりません。")
        except Exception as e:
            print(f"エラーが発生しました: {e}")
    
    def read_all_trial_stimuli_frame_list(self, dir_path):
        all_stimuli_frame_lists = []
        for trial_num in range(1, 11):
            file_name = os.path.join(dir_path, f'*trial{trial_num}*')
            file_name = glob.glob(file_name)[0]
            if file_name is None:
                print(f"Trial {trial_num}のファイルが見つかりません。")
                continue
            stimuli_frame_list = self.read_stimuli_frame_list(file_name)
            all_stimuli_frame_lists.append(stimuli_frame_list)
        
        return all_stimuli_frame_lists
        
    def read_stimulus_order(self, file_name):
        # 抽出したTrial Definitionを格納するリスト
        trial_definitions = []

        # データセクションに入ったかどうかのフラグ
        data_section_started = False
        # ヘッダー行をスキップしたかどうかのフラグ
        header_skipped = False

        try:
            # ファイルを開く
            with open(file_name, 'r', encoding='utf-8') as f:
                for line in f:
                    # 行末の改行などを除去
                    line = line.strip()

                    # '##Trial Data' という行を見つけたら、データセクション開始フラグを立てる
                    if line == '##Trial Data':
                        data_section_started = True
                        continue  # ##Trial Dataの行自体は処理しない

                    # データセクションが始まっていなければ、次の行へ
                    if not data_section_started:
                        continue

                    # データセクションが始まった直後の行（ヘッダー行）をスキップする
                    if not header_skipped:
                        header_skipped = True
                        continue  # ヘッダー行をスキップ

                    # データ行の処理
                    # (data_section_started と header_skipped が両方 True の場合)
                    if line:  # 空行は無視
                        parts = line.split('\t')  # タブで行を分割
                        
                        # 5番目の列（インデックス4）が存在するか確認
                        if len(parts) > 4:
                            trial_definition = parts[4]  # 5番目の要素を取得
                            trial_definitions.append(trial_definition)

            # 結果の出力
            #print("抽出されたTrial Definitionのリスト:")
            ret = []
            for td in trial_definitions:
                ret.append(self.stim_name_map.get(td, td))
            #print(ret)
            return ret

        except FileNotFoundError:
            print(f"エラー: ファイル '{file_name}' が見つかりません。")
        except Exception as e:
            print(f"エラーが発生しました: {e}")
        
    def read_all_trial_stimuli_order(self, dir_path):
        all_stimuli_order = []
        for trial_num in range(1, 11):
            file_name = os.path.join(dir_path, f'*_trial{trial_num}_*.txt')
            file_name = glob.glob(file_name)[0]
            if file_name is None:
                print(f"Trial {trial_num}のファイルが見つかりません。")
                continue
            stimuli_order = self.read_stimulus_order(file_name)
            all_stimuli_order.append(stimuli_order)
        
        return all_stimuli_order
        
    def get_stim_index_of_each_trial(self, stim: str, stim_order: list, stim_num_recording:int, rec: int, fps: int):
        ret = []
        len_one_trial = stim_num_recording*rec*fps
        n_frame_of_each_rec = fps*rec
        for i in range(len(stim_order)):
            frame_of_stim_start = stim_order[i].index(stim) * n_frame_of_each_rec
            ret.append(frame_of_stim_start+len_one_trial*i)
        return ret

    def get_excitement(self, avg_baseline, avg_post, threshold=0.05):
            num_iter = 2**10
            pre_a = avg_baseline
            post_a = avg_post

            real_statistic = np.mean(post_a) - np.mean(pre_a)

            shuffle_statistics = []
            for i in range(1, num_iter):
                i_bin = bin(i)[2:].zfill(10)

                pre_a_suffle = []
                post_a_suffle = []
                for n, k in enumerate(i_bin):
                    if k == "0":
                        pre_a_suffle.append(pre_a[n])
                        post_a_suffle.append(post_a[n])
                    else:
                        pre_a_suffle.append(post_a[n])
                        post_a_suffle.append(pre_a[n])
                shuffle_statistics.append(np.mean(post_a_suffle) - np.mean(pre_a_suffle))
            shuffle_statistics.sort()
            rank = bisect.bisect_right(shuffle_statistics, real_statistic)

            act_rank = int((num_iter-1) - threshold/2 * (num_iter-1))
            inh_rank = int(threshold/2 * (num_iter-1))

            if rank > act_rank :
                return 1
            elif rank < inh_rank:
                return -1
            else:
                return 0

    def calc_zscore(self, whole_trace,  whole_trace_for_test, stim_order, tailpinch_ttl, whitenoise_ttl, output_path, stim_num_recording):
        rec = self.rec
        fps = self.fps
        base_sec = self.base_sec
        after_sec = self.after_sec
        eps = 1e-5 

        n_frame_of_each_rec = fps*rec
        new_trace = np.zeros_like(whole_trace)
        new_trace_for_test = np.zeros_like(whole_trace_for_test)

        for n_stim, stim in enumerate(self.stim_list_computing):
            stim_index = self.get_stim_index_of_each_trial(stim, stim_order, stim_num_recording, rec, fps)
            for trial in range(10):
                frame = stim_index[trial]
                rec_start_frame = n_stim*n_frame_of_each_rec*10+trial*n_frame_of_each_rec
                new_trace[:, rec_start_frame:rec_start_frame+n_frame_of_each_rec] = whole_trace[:,frame:frame+n_frame_of_each_rec]
                new_trace_for_test[:, rec_start_frame:rec_start_frame+n_frame_of_each_rec] = whole_trace_for_test[:,frame:frame+n_frame_of_each_rec]

        new_trace = pd.DataFrame(new_trace).to_csv(os.path.join(output_path, "sorted_trace.csv"))
        new_trace_for_test = pd.DataFrame(new_trace_for_test).to_csv(os.path.join(output_path, "sorted_denoised_trace.csv"))

        zscores = {stim:np.zeros((whole_trace.shape[0], fps*(base_sec+after_sec))) for stim in self.stim_list_computing}
        excitements = {stim:np.zeros((whole_trace.shape[0])) for stim in self.stim_list_computing}
        excitements_after_stim = {stim:np.zeros((whole_trace.shape[0])) for stim in self.stim_list_computing}
        trace_all_trial = [[] for _ in range(whole_trace.shape[0])]
        trace_all_trial_raw = [[] for _ in range(whole_trace.shape[0])]
        trace_all_trial_denoised = [[] for _ in range(whole_trace.shape[0])]

        for stim in self.stim_list_computing:
            stim_index = self.get_stim_index_of_each_trial(stim, stim_order, stim_num_recording, rec, fps)

            for cell in range(whole_trace.shape[0]):
                for_statistical_test = {"base":[], "aftr":[], "aftr3sec":[]}
                for_statistical_test_denoised = {"base":[], "aftr":[], "aftr3sec":[]}
                
                for i, frame in enumerate(stim_index):
                    
                    if stim == "tailpinch":
                        stim_frame = tailpinch_ttl[i]
                    if stim == "whitenoise100db" or stim == "whitenoise70db" or stim == "whitenoise":
                        stim_frame = whitenoise_ttl[i]
                    else:
                        stim_frame = 148

                    trace = whole_trace[cell, frame:frame+n_frame_of_each_rec]
                    trace_for_test = whole_trace_for_test[cell, frame:frame+n_frame_of_each_rec]
                    stim_frame = tailpinch_ttl[i] if stim=="taiilpinch" else 148
                    
                    base_trace = trace[stim_frame-fps*base_sec:stim_frame]
                    heatmap_trace = trace[stim_frame-fps*base_sec:stim_frame+fps*after_sec]
                    trace_for_test = trace_for_test[stim_frame-fps*base_sec:stim_frame+fps*after_sec]
                    base_avg = np.mean(base_trace)
                    base_std = np.std(base_trace,ddof=0)

                    for_statistical_test_denoised["base"].append(trace_for_test[:base_sec*fps].mean())
                    for_statistical_test_denoised["aftr"].append(trace_for_test[(base_sec+self.stim_offset_sec)*fps:(base_sec*2+self.stim_offset_sec)*fps].mean())
                    for_statistical_test_denoised["aftr3sec"].append(trace_for_test[base_sec*2*fps:base_sec*3*fps].mean())

                    for_statistical_test["base"].append(heatmap_trace[:base_sec*fps].mean())
                    for_statistical_test["aftr"].append(heatmap_trace[(base_sec+1)*fps:(base_sec*2+1)*fps].mean())
                    for_statistical_test["aftr3sec"].append(heatmap_trace[base_sec*2*fps:base_sec*3*fps].mean())

                    trace_all_trial_raw[cell].extend(heatmap_trace)
                    trace_all_trial_denoised[cell].extend(trace_for_test)

                    heatmap_trace = (heatmap_trace - base_avg) / (base_std + eps)
                    
                    zscores[stim][cell] += heatmap_trace
                    trace_all_trial[cell].extend(heatmap_trace)
                
                if self.use_denoised:
                    cell_state = self.get_excitement(for_statistical_test_denoised["base"], for_statistical_test_denoised["aftr"])
                    cell_state_after_stimulus = self.get_excitement(for_statistical_test_denoised["base"], for_statistical_test_denoised["aftr3sec"])
                else:
                    cell_state = self.get_excitement(for_statistical_test["base"], for_statistical_test["aftr"])
                    cell_state_after_stimulus = self.get_excitement(for_statistical_test["base"], for_statistical_test["aftr3sec"])
                
                if self.statistical_plot:

                    pre_raw = for_statistical_test["base"]
                    post_raw = for_statistical_test["aftr"]
                    post_raw_3sec = for_statistical_test["aftr3sec"]
                    pre_denoised = for_statistical_test_denoised["base"]
                    post_denoised = for_statistical_test_denoised["aftr"]
                    post_denoised_3sec = for_statistical_test_denoised["aftr3sec"]

                    fig, ax = plt.subplots(2, 2, figsize=(10, 10))
                    # ax[0].scatter([0 for _ in range(len(pre_raw))], pre_raw)
                    # ax[0].scatter([1 for _ in range(len(post_raw))], post_raw)
                    # ax[1].scatter([0 for _ in range(len(pre_denoised))], pre_denoised)
                    # ax[1].scatter([1 for _ in range(len(post_denoised))], post_denoised)

                    cm = plt.get_cmap("viridis")
                    for i in range(10):
                        ax[0, 0].plot([0, 1], [pre_raw[i], post_raw[i]], color=cm(i/10))
                        ax[0, 1].plot([0, 1], [pre_denoised[i], post_denoised[i]], color=cm(i/10))
                        ax[1, 0].plot([0, 1], [pre_raw[i], post_raw_3sec[i]], color=cm(i/10))
                        ax[1, 1].plot([0, 1], [pre_denoised[i], post_denoised_3sec[i]], color=cm(i/10))

                    plt.title(f"cell {cell} ; stim {stim} ; state {cell_state} ; state after stim {cell_state_after_stimulus}")
                    os.makedirs(os.path.join(output_path, "statistics_plot", stim), exist_ok=True)
                    plt.savefig(os.path.join(output_path, "statistics_plot", stim,f"cell{cell}.png"))
                    plt.close()
                
                
                zscores[stim][cell]/=10
                excitements[stim][cell] = cell_state
                excitements_after_stim[stim][cell] = cell_state_after_stimulus

        zscores_w = pd.DataFrame(np.concatenate([zscores[stim] for stim in self.stim_list_computing], axis=1))
        zscores_w.index = [i+1 for i in range(zscores[self.stim_list_computing[0]].shape[0])]
        excitement_w = pd.DataFrame(excitements)
        excitement_w.index = [i+1 for i in range(zscores[self.stim_list_computing[0]].shape[0])]
        excitement_as_w = pd.DataFrame(excitements_after_stim)
        excitement_as_w.index = [i+1 for i in range(zscores[self.stim_list_computing[0]].shape[0])]

        zscores_w.to_csv(os.path.join(output_path, "zscores.csv"))
        excitement_w.to_csv(os.path.join(output_path, "excitement.csv"))
        excitement_as_w.to_csv(os.path.join(output_path, "excitement_after_stim.csv"))

        for i, stim in enumerate(self.stim_list_computing):
            pth_ech_stm = os.path.join(output_path, stim)
            os.makedirs(pth_ech_stm, exist_ok=True)

            excitement_w[stim].to_csv(os.path.join(pth_ech_stm, "excitement.csv"))

            pd.DataFrame(zscores[stim]).to_csv(os.path.join(pth_ech_stm, "trial_wise_avgeraged_zscored_trace.csv"))
            all_trial_total_frame = (base_sec+after_sec)*fps*10
            pd.DataFrame(np.array(trace_all_trial)[:, i*all_trial_total_frame:(i+1)*all_trial_total_frame]).to_csv(os.path.join(pth_ech_stm, "zscored_trace.csv"))
            pd.DataFrame(np.array(trace_all_trial_raw)[:, i*all_trial_total_frame:(i+1)*all_trial_total_frame]).to_csv(os.path.join(pth_ech_stm, "raw_trace.csv"))
            pd.DataFrame(np.array(trace_all_trial_denoised)[:, i*all_trial_total_frame:(i+1)*all_trial_total_frame]).to_csv(os.path.join(pth_ech_stm, "denoised_trace.csv"))

        trace_all_trial = pd.DataFrame(trace_all_trial)
        trace_all_trial.to_csv(os.path.join(output_path, "trace_all_trial.csv"))
        trace_all_trial_raw = pd.DataFrame(trace_all_trial_raw)
        trace_all_trial_raw.to_csv(os.path.join(output_path, "trace_all_trial_raw.csv"))
        trace_all_trial_denoised = pd.DataFrame(trace_all_trial_denoised)
        trace_all_trial_denoised.to_csv(os.path.join(output_path, "trace_all_trial_denoised.csv"))

    def process_all(self):
        for i, dir_path in enumerate(self.dir_list):
            print("Processing directory:", dir_path)
            trace = pd.read_csv(os.path.join(dir_path, "result", "trace.csv"), index_col=0).to_numpy()
            noise = pd.read_csv(os.path.join(dir_path, "result", "res.csv"), index_col=0).to_numpy()
            whole_trace = trace + noise
            
            if self.analysis_type == "control":
                whole_trace = whole_trace[:,:6000]
            elif self.analysis_type == "aversive":
                whole_trace = whole_trace[:,6000:]

            print(whole_trace.shape)
            
            if self.analysis_type == "aversive":
                if self.auto_collect_stim_order[i]:            
                    stim_order = self.read_all_trial_stimuli_order(os.path.join(dir_path, "log", "stim_order"))
                else:
                    stim_order = pd.read_csv(os.path.join(dir_path, "stim.csv"), index_col=0).to_numpy().tolist()
            elif self.analysis_type == "control":
                stim_order = [["sucrose", "whitenoise70db"] for _ in range(10)]
            else:
                raise TypeError("analysis_typeにはcontrolかaversiveのどちらかを入力してください")

            if self.analysis_type == "aversive":
                if self.auto_collect_ttl[i]:
                    ttl_list = self.read_all_trial_stimuli_frame_list(os.path.join(dir_path, "log", "ttl"))
                    tailpinch_order = [stim_order[i].index("tailpinch") for i in range(10)]
                    tailpinch_ttl = [ttl_list[i][tailpinch_order[i]] for i in range(10)]
                    whitenoise_ttl = [148 for _ in range(10)]
                else:
                    ttl_list = pd.read_csv(os.path.join(dir_path, "tailpinch_ttl.csv"), index_col=0)
                    tailpinch_ttl = ttl_list.iloc[0].to_numpy().tolist()
                    if len(ttl_list.index) > 1:
                        whitenoise_ttl = ttl_list.iloc[1].to_numpy().tolist()
                    else:
                        whitenoise_ttl = [148 for _ in range(10)]
            elif self.analysis_type == "control":
                tailpinch_ttl = [148 for _ in range(10)]
                whitenoise_ttl = [148 for _ in range(10)]
            else:
                raise TypeError("analysis_typeにはcontrolかaversiveのどちらかを入力してください")
            
            output_subdir = os.path.join(self.output_path, os.path.basename(dir_path))
            os.makedirs(output_subdir, exist_ok=True)
            print(stim_order)
            self.calc_zscore(whole_trace, trace, stim_order, tailpinch_ttl, whitenoise_ttl, output_subdir, len(stim_order[0]))

class merge_data():
    
    def __init__(
            self, 
            zscore_paths, 
            excitement_paths, 
            save_dir, 
            stim_order,
            fr=15, 
            base_sec=2, 
            after_stim_sec=8, ):
        
        self.base_sec = base_sec
        self.after_sec = after_stim_sec
        self.fr = fr
        self.len_each_stim = fr*(base_sec+after_stim_sec)
        self.zscore_paths = zscore_paths
        self.excitement_paths = excitement_paths

        self.stim_order = stim_order
        
        if len(self.excitement_paths) == 0:
            self.excitement = False
        else:
            self.excitement = True

        print(self.zscore_paths)

        self.zscore_w = []
        
        for zs_path in self.zscore_paths:
            zs_per_subject = []
            for stim in self.stim_order:
                zs_per_subject.append(pd.read_csv(os.path.join(zs_path, stim, "trial_wise_avgeraged_zscored_trace.csv"),index_col=0))
            self.zscore_w.append(pd.concat(zs_per_subject, axis=1))

        self.zscore_w = pd.concat(self.zscore_w, axis=0)
        self.zscore_w = self.zscore_w.reset_index(drop=True)
        
        self.excitement_w = []
        if self.excitement:
            for ex_path in self.excitement_paths:
                ex_per_subject = []
                for stim in stim_order:
                    ex_per_subject.append(pd.read_csv(os.path.join(ex_path,stim, "excitement.csv"), index_col=0))
                self.excitement_w.append(pd.concat(ex_per_subject,axis=1))
            self.excitement_w = pd.concat(self.excitement_w, axis=0)
            self.excitement_w = self.excitement_w.reset_index(drop=True)

        
        print(self.zscore_w.index)
        
        #print(len(self.zscore_w))
        
        #print(self.zscore_w.head())
        #print(self.excitement_w.head())
        
        self.save_dir = save_dir
        
        try:
            os.mkdir(save_dir)
        except:
            pass
        
        
        
    def pca(self, for_clustering=None):
        if for_clustering is not None:
            pca = PCA(random_state=42)  
            self.pca_score = pca.fit_transform(for_clustering)  
            self.pca_cnt = pd.DataFrame([pca.explained_variance_ratio_, pca.explained_variance_ratio_.cumsum()])
            print(self.pca_cnt[:7])
        else:
            pca = PCA(random_state=42)  
            self.pca_score = pca.fit_transform(self.zscore_w)  
            self.pca_cnt = pd.DataFrame([pca.explained_variance_ratio_, pca.explained_variance_ratio_.cumsum()])
            print(self.pca_cnt[:7])

    def clustering(self, pc, method="ward", metric="euclidean", optimal_ordering=False):
        #print(self.pca_score)
        self._pca_score = self.pca_score[:,:pc]
        score_ = pd.DataFrame(self._pca_score, columns=[f"p{i+1}" for i in range(pc)])
        
        Z = linkage(score_, method=method, metric=metric, optimal_ordering=optimal_ordering)
        self.z = Z
        self.cell_order = dendrogram(Z, labels=score_.index,orientation = 'right', color_threshold = 1, link_color_func=lambda _: "black")["ivl"]
        plt.axis("off")
        plt.savefig(os.path.join(self.save_dir, "dendrogram_{method}_{metric}.png"))
        
        for i in range(len(self.cell_order)):
            self.cell_order[i] += 1
    
    def sort_by_clstering_result(self):
        #print(self.zscore_w.head())
        #print(sorted(self.cell_order))
        self.zscore_w_sorted = self.zscore_w.reindex(index=np.array(self.cell_order)-1).reset_index(drop=True)
        for i in range(len(self.stim_order)):
            trace_ = self.zscore_w_sorted.iloc[:, i*self.len_each_stim:(i+1)*self.len_each_stim]
            trace_ = trace_.set_axis([i+1 for i in range(len(trace_.index))], axis="index")
            trace_ = trace_.set_axis([i/self.fr-self.base_sec for i in range(trace_.shape[1])], axis="columns")
            trace_.to_csv(os.path.join(self.save_dir, f"{self.stim_order[i]}_zscores_sorted.csv"))
        
        if self.excitement:
            self.excitement_w = self.excitement_w.reindex(index=np.array(self.cell_order)-1).reset_index(drop=True)
            self.excitement_w.to_csv(os.path.join(self.save_dir, "excitement_sorted.csv"))
        
        return np.array(self.cell_order)-1
            
    def get_plot_for_each_cluster(self, stim_drawn, t=4, criterion='maxclust', colors=["red", "blue", "green", "brown"],):
        clusters = fcluster(self.z, t=t, criterion=criterion)
        zscores_for_vis = self.zscore_w
        zscores_for_vis["cluster"] = [c for c in clusters]
        
        fig, ax = plt.subplots(4,t, figsize=(30, 30))
        for c in zscores_for_vis["cluster"].unique():
            zs_c = zscores_for_vis.query("cluster==@c")
            
            zs_c_for_ex_time_cp = {stim:[] for stim in self.stim_order}
            zs_c_for_max_cp = {stim:[] for stim in self.stim_order}
            for i, stim in enumerate(stim_drawn):
            
                zs_c_stim = zs_c.iloc[:, self.len_each_stim*i:self.len_each_stim*(i+1)].to_numpy()
                zs_c_stim = zs_c_stim[:, (self.base_sec-2)*self.fr:]
                
                zs_c_stim_mean = zs_c_stim.mean(axis=0)
                zs_c_stim_std = zs_c_stim.std(ddof=1, axis=0) / np.sqrt(zs_c_stim.shape[0])
                x = [i/self.fr-2 for i in range(zs_c_stim.shape[1])]
                print(c, i)
                ax[0][c-1].plot(x, zs_c_stim_mean, label=stim, color=colors[i])
                ax[0][c-1].fill_between(x, zs_c_stim_mean+zs_c_stim_std, zs_c_stim_mean-zs_c_stim_std,  alpha=0.2,color=colors[i])
                ax[0][c-1].axvline(0, color="black", linestyle="--")
                ax[0][c-1].set_title(f"cluster {c} ; cell number: {len(zs_c)}")
                ax[0][c-1].legend()
                ax[0][c-1].set_xlabel("time from stimulus onset (s)")
                ax[0][c-1].set_ylabel("z-score")
                ax[0][c-1].set_ylim(-2.5, 6)
                ax[0][c-1].set_xlim(-2, self.after_sec)
                
                ax[1][c-1].plot(x, zs_c_stim_mean, label=stim, color=colors[i])
                ax[1][c-1].fill_between(x, zs_c_stim_mean+zs_c_stim_std, zs_c_stim_mean-zs_c_stim_std,  alpha=0.2,color=colors[i])
                ax[1][c-1].axvline(0, color="black", linestyle="--")
                ax[1][c-1].set_title(f"cluster {c} ; cell number: {len(zs_c)}")
                ax[1][c-1].legend()
                ax[1][c-1].set_xlabel("time from stimulus onset (s)")
                ax[1][c-1].set_ylabel("z-score")
                #ax[1][c-1].set_ylim(-2.5, 15)
                ax[1][c-1].set_xlim(-2, self.after_sec)
                
                #zs_c_for_max_cp[stim] = self.get_time_over_th(self.cumsum_mod(zs_c_stim),th=0.1)
            """    
            zs_c_for_max_cp_conc = []
            stim_list = []
            for stim in self.stim_order:
                zs_c_for_max_cp_conc.extend(zs_c_for_max_cp[stim])
                stim_list += [stim for _ in range(len(zs_c_for_max_cp[stim]))]
            
            zs_c_for_max_cp_df = pd.DataFrame({"maxmul_time":zs_c_for_max_cp_conc, "stimulus":stim_list})
            #stats_test.stats_test(zs_c_for_max_cp_df, val_col="maxmul_time", group_col="stimulus")
            sns.boxplot(x="stimulus", y="maxmul_time", data=zs_c_for_max_cp_df, ax=ax[4][c-1])
            f_statistic, p_value = f_oneway(*[zs_c_for_max_cp[stim] for stim in self.stim_order])
            ax[4][c-1].set_title(f"f_statistic:{f_statistic} p_value:{p_value}")
            sns.swarmplot(x="stimulus", y="maxmul_time", data=zs_c_for_max_cp_df, ax=ax[4][c-1])
            """
        fig.savefig(os.path.join(self.save_dir, "zscores_plot_for_each_cluster.png"))

        return zscores_for_vis

    def cumsum_mod(self, a):
        new_a = []
        for i in range(a.shape[0]):
            l = a[i, :]
            new_l = [l[0]]

            for k in range(len(l)-1):
                new_l.append(new_l[-1]+max(0, l[k+1]))
            new_l /= new_l[-1]
            new_a.append(new_l) 

        return np.array(new_a).squeeze()
    
    def get_time_over_th(self, a, th):
        ret = []
        for i in range(a.shape[0]):
            l=a[i]
            for k in range(len(l)):
                if l[k] > th:
                    if k < self.base_sec*self.fr:
                        break
                    ret.append((k-self.base_sec*self.fr) / self.fr)
                    break
        print(ret)
        return ret
        
    
    def culc_corr(self, cmap="Blues", annot=True):
        print(len(self.zscore_for_corr[self.stim_order[0]]))
        corr = self.zscore_for_corr.corr()
        
        sns.heatmap(corr, cmap=cmap, annot=annot, vmax=1, vmin=-1)
        plt.savefig(os.path.join(self.save_dir, "corr_heatmap.png"))