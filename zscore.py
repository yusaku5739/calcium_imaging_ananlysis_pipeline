"""
zscore.py
---------
Calcium imaging data analysis: z-score calculation and cell clustering.
カルシウムイメージングデータ解析: z スコア計算とセルクラスタリング。
"""

import bisect
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.decomposition import PCA

# Default frame index used when no TTL signal is available.
# TTL 信号がない場合に使用するデフォルトのフレームインデックス。
DEFAULT_STIM_FRAME = 148

# Number of trials per recording session.
# 1 記録セッションあたりのトライアル数。
N_TRIALS = 10


class ZScoreCalculator:
    """Calculate z-scores for calcium imaging data across stimuli.

    カルシウムイメージングデータの刺激ごとの z スコアを計算するクラス。
    """

    def __init__(
        self,
        dir_list: list,
        output_path: str,
        auto_collect_stim_order: bool = True,
        auto_collect_ttl: bool = True,
        base_sec: int = 2,
        after_sec: int = 8,
        stim_offset_sec: int = 1,
        stim_list_computing: list = None,
        analysis_type: str = "control",
        use_denoised: bool = False,
        statistical_plot: bool = False,
        protocol_type: list = None,
        test_with_five_quinine_stim: bool = False,
    ):
        self.dir_list = dir_list
        self.output_path = output_path
        os.makedirs(self.output_path, exist_ok=True)

        # Mapping from raw stimulus file names to human-readable labels.
        # 生の刺激ファイル名から可読ラベルへのマッピング。
        self.stim_name_map = {
            "Sound_whitenoise70db_r20_iti60": "whitenoise70db",
            "Sound_whitenoise100db_r20_iti60": "whitenoise100db",
            "manual_ttl_r20_iti60s": "tailpinch",
            "odor_A_r20_o3_iti60s": "2MT",
            "liquid2_r20_iti60s": "sucrose",
            "quinine_r20_iti60s": "quinine",
        }

        self.stim_list_computing = stim_list_computing or [
            "tailpinch",
            "2MT",
            "quinine",
            "whitenoise100db",
        ]
        self.rec = 20           # Recording duration per stimulus (seconds) / 刺激あたりの記録時間 (秒)
        self.fps = 15           # Frames per second / フレームレート
        self.base_sec = base_sec
        self.after_sec = after_sec
        self.stim_offset_sec = stim_offset_sec
        self.auto_collect_stim_order = auto_collect_stim_order
        self.auto_collect_ttl = auto_collect_ttl
        self.analysis_type = analysis_type
        self.use_denoised = use_denoised  # bool: use denoised trace for statistical test / 統計検定にデノイズトレースを使用するか
        self.statistical_plot = statistical_plot
        self.protocol_type = protocol_type if protocol_type is not None else ["new" for _ in dir_list]
        self.test_with_five_quinine_stim = test_with_five_quinine_stim

    # ------------------------------------------------------------------
    # File I/O helpers / ファイル入出力ヘルパー
    # ------------------------------------------------------------------

    def read_stimuli_frame_list(self, file_name: str) -> list:
        """Read TTL frame indices from a log file.

        ログファイルから TTL フレームインデックスのリストを読み込む。

        Parameters / パラメータ
        ----------
        file_name : str
            Path to the log file. / ログファイルのパス。

        Returns / 戻り値
        -------
        list of int
            Frame indices for each stimulus onset. / 各刺激開始フレームのインデックス。
        """
        stimuli_frame_list = []
        try:
            with open(file_name, "r", encoding="utf-8") as f:
                lines = f.readlines()

            for i, line in enumerate(lines):
                if "stimuli_frame_list" in line and i + 1 < len(lines):
                    numbers_line = lines[i + 1].strip()
                    stimuli_frame_list = [
                        int(num)
                        for num in numbers_line.split(",")
                        if num.strip().isdigit()
                    ]
                    break

        except FileNotFoundError:
            print(f"エラー / Error: ファイル '{file_name}' が見つかりません。")
        except Exception as exc:
            print(f"エラー / Error: {exc}")

        return stimuli_frame_list

    def read_all_trial_stimuli_frame_list(self, dir_path: str) -> list:
        """Read TTL frame lists for all trials.

        全トライアルの TTL フレームリストを読み込む。

        Parameters / パラメータ
        ----------
        dir_path : str
            Directory containing per-trial log files. / トライアルごとのログファイルがあるディレクトリ。

        Returns / 戻り値
        -------
        list of list of int
            TTL frame lists for each trial. / 各トライアルの TTL フレームリスト。
        """
        all_stimuli_frame_lists = []
        for trial_num in range(1, N_TRIALS + 1):
            pattern = os.path.join(dir_path, f"*trial{trial_num}*")
            matches = glob.glob(pattern)
            if not matches:
                print(
                    f"Trial {trial_num} のファイルが見つかりません。/ File for trial {trial_num} not found."
                )
                continue
            stimuli_frame_list = self.read_stimuli_frame_list(matches[0])
            all_stimuli_frame_lists.append(stimuli_frame_list)

        return all_stimuli_frame_lists

    def read_stimulus_order(self, file_name: str) -> list:
        """Parse stimulus order from a Bonsai/custom log file.

        Bonsai / カスタムログファイルから刺激の提示順序を解析する。

        Parameters / パラメータ
        ----------
        file_name : str
            Path to the log file. / ログファイルのパス。

        Returns / 戻り値
        -------
        list of str
            Human-readable stimulus names in presentation order. / 提示順の可読刺激名リスト。
        """
        trial_definitions = []
        data_section_started = False
        header_skipped = False

        try:
            with open(file_name, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()

                    if line == "##Trial Data":
                        data_section_started = True
                        continue

                    if not data_section_started:
                        continue

                    if not header_skipped:
                        header_skipped = True
                        continue

                    if line:
                        parts = line.split("\t")
                        if len(parts) > 4:
                            trial_definitions.append(parts[4])

        except FileNotFoundError:
            print(f"エラー / Error: ファイル '{file_name}' が見つかりません。")
        except Exception as exc:
            print(f"エラー / Error: {exc}")

        return [self.stim_name_map.get(td, td) for td in trial_definitions]

    def read_all_trial_stimuli_order(self, dir_path: str) -> list:
        """Read stimulus presentation order for all trials.

        全トライアルの刺激提示順序を読み込む。

        Parameters / パラメータ
        ----------
        dir_path : str
            Directory containing per-trial log files. / トライアルごとのログファイルがあるディレクトリ。

        Returns / 戻り値
        -------
        list of list of str
            Stimulus order for each trial. / 各トライアルの刺激順序。
        """
        all_stimuli_order = []
        for trial_num in range(1, N_TRIALS + 1):
            pattern = os.path.join(dir_path, f"*_trial{trial_num}_*.txt")
            matches = glob.glob(pattern)
            if not matches:
                print(
                    f"Trial {trial_num} のファイルが見つかりません。/ File for trial {trial_num} not found."
                )
                continue
            stimuli_order = self.read_stimulus_order(matches[0])
            all_stimuli_order.append(stimuli_order)

        return all_stimuli_order

    # ------------------------------------------------------------------
    # Core computation / コア計算
    # ------------------------------------------------------------------

    def get_stim_index_of_each_trial(
        self,
        stim: str,
        stim_order: list,
        stim_num_recording: int,
        rec: int,
        fps: int,
    ) -> list:
        """Compute the absolute start frame of a given stimulus in each trial.

        各トライアルにおける指定刺激の絶対開始フレームを計算する。

        Parameters / パラメータ
        ----------
        stim : str
            Stimulus name. / 刺激名。
        stim_order : list of list of str
            Stimulus presentation order per trial. / トライアルごとの刺激提示順序。
        stim_num_recording : int
            Number of stimuli per recording block. / 1 記録ブロックあたりの刺激数。
        rec : int
            Duration of each recording (seconds). / 各記録の長さ (秒)。
        fps : int
            Frame rate. / フレームレート。

        Returns / 戻り値
        -------
        list of int
            Absolute start frame indices. / 絶対開始フレームインデックスのリスト。
        """
        frames_per_trial = stim_num_recording * rec * fps
        frames_per_rec = fps * rec
        ret = []
        for trial_idx, order in enumerate(stim_order):
            stim_position = order.index(stim)
            frame_of_stim_start = stim_position * frames_per_rec
            ret.append(frame_of_stim_start + frames_per_trial * trial_idx)
        return ret

    def get_excitement(
        self,
        avg_baseline: list,
        avg_post: list,
        threshold: float = 0.05,
    ) -> int:
        """Determine cell excitability via exhaustive permutation test.

        全置換検定によりセルの興奮状態を判定する。

        Parameters / パラメータ
        ----------
        avg_baseline : list of float
            Per-trial baseline mean activity. / トライアルごとのベースライン平均活動。
        avg_post : list of float
            Per-trial post-stimulus mean activity. / トライアルごとの刺激後平均活動。
        threshold : float
            Significance level (alpha). / 有意水準 (アルファ)。

        Returns / 戻り値
        -------
        int
            1 (activated), -1 (inhibited), or 0 (no change).
            1 (興奮), -1 (抑制), または 0 (変化なし)。
        """
        length = len(avg_baseline)
        num_iter = 2 ** length
        pre_a = avg_baseline
        post_a = avg_post

        real_statistic = np.mean(post_a) - np.mean(pre_a)

        shuffle_statistics = []
        for k in range(1, num_iter):
            bit_pattern = bin(k)[2:].zfill(length)
            pre_shuffled = []
            post_shuffled = []
            for n, bit in enumerate(bit_pattern):
                if bit == "0":
                    pre_shuffled.append(pre_a[n])
                    post_shuffled.append(post_a[n])
                else:
                    pre_shuffled.append(post_a[n])
                    post_shuffled.append(pre_a[n])
            shuffle_statistics.append(np.mean(post_shuffled) - np.mean(pre_shuffled))

        shuffle_statistics.sort()
        rank = bisect.bisect_right(shuffle_statistics, real_statistic)

        act_rank = int((num_iter - 1) - threshold / 2 * (num_iter - 1))
        inh_rank = int(threshold / 2 * (num_iter - 1))

        if rank > act_rank:
            return 1
        elif rank < inh_rank:
            return -1
        else:
            return 0

    def _get_stim_frame(self, stim: str, trial_idx: int, tailpinch_ttl: list, whitenoise_ttl: list) -> int:
        """Return the within-recording onset frame for the given stimulus.

        指定刺激の記録内開始フレームを返す。

        Tailpinch onsets are read from TTL signals; all other
        stimuli use a fixed default frame (DEFAULT_STIM_FRAME).
        テイルピンチの開始は TTL 信号から読み取り、
        それ以外の刺激は固定のデフォルトフレーム (DEFAULT_STIM_FRAME) を使用する。
        """
        if stim == "tailpinch":
            return tailpinch_ttl[trial_idx]
        else:
            return DEFAULT_STIM_FRAME

    def calc_zscore(
        self,
        whole_trace: np.ndarray,
        whole_trace_for_test: np.ndarray,
        stim_order: list,
        tailpinch_ttl: list,
        whitenoise_ttl: list,
        output_path: str,
        stim_num_recording: int,
    ) -> None:
        """Compute per-cell, per-stimulus z-scores and save results.

        セルごと・刺激ごとの z スコアを計算して結果を保存する。

        Parameters / パラメータ
        ----------
        whole_trace : np.ndarray, shape (n_cells, n_frames)
            Raw fluorescence trace. / 生の蛍光トレース。
        whole_trace_for_test : np.ndarray, shape (n_cells, n_frames)
            Denoised trace used for statistical testing. / 統計検定に使用するデノイズトレース。
        stim_order : list of list of str
            Stimulus order for each trial. / 各トライアルの刺激順序。
        tailpinch_ttl : list of int
            Per-trial tailpinch onset frames. / トライアルごとのテイルピンチ開始フレーム。
        whitenoise_ttl : list of int
            Per-trial whitenoise onset frames. / トライアルごとのホワイトノイズ開始フレーム。
        output_path : str
            Directory to save output files. / 出力ファイルの保存ディレクトリ。
        stim_num_recording : int
            Number of stimuli per recording block. / 1 記録ブロックあたりの刺激数。
        """
        rec = self.rec
        fps = self.fps
        base_sec = self.base_sec
        after_sec = self.after_sec
        eps = 1e-5  # Numerical stability term / 数値安定化項

        n_frame_per_rec = fps * rec
        n_cells = whole_trace.shape[0]

        # ----------------------------------------------------------------
        # Re-order traces by stimulus type and save.
        # 刺激タイプ順にトレースを並べ替えて保存する。
        # ----------------------------------------------------------------
        sorted_trace = np.zeros_like(whole_trace)
        sorted_trace_for_test = np.zeros_like(whole_trace_for_test)

        for n_stim, stim in enumerate(self.stim_list_computing):
            stim_index = self.get_stim_index_of_each_trial(
                stim, stim_order, stim_num_recording, rec, fps
            )
            for trial_idx in range(N_TRIALS):
                src_frame = stim_index[trial_idx]
                dst_start = n_stim * n_frame_per_rec * N_TRIALS + trial_idx * n_frame_per_rec
                sorted_trace[:, dst_start : dst_start + n_frame_per_rec] = (
                    whole_trace[:, src_frame : src_frame + n_frame_per_rec]
                )
                sorted_trace_for_test[:, dst_start : dst_start + n_frame_per_rec] = (
                    whole_trace_for_test[:, src_frame : src_frame + n_frame_per_rec]
                )

        pd.DataFrame(sorted_trace).to_csv(os.path.join(output_path, "sorted_trace.csv"))
        pd.DataFrame(sorted_trace_for_test).to_csv(
            os.path.join(output_path, "sorted_denoised_trace.csv")
        )

        # ----------------------------------------------------------------
        # Allocate result containers.
        # 結果格納用コンテナを確保する。
        # ----------------------------------------------------------------
        zscores = {
            stim: np.zeros((n_cells, fps * (base_sec + after_sec)))
            for stim in self.stim_list_computing
        }
        excitements = {stim: np.zeros(n_cells) for stim in self.stim_list_computing}
        excitements_after_stim = {
            stim: np.zeros(n_cells) for stim in self.stim_list_computing
        }
        trace_all_trial = [[] for _ in range(n_cells)]
        trace_all_trial_raw = [[] for _ in range(n_cells)]
        trace_all_trial_denoised = [[] for _ in range(n_cells)]

        # ----------------------------------------------------------------
        # Main loop: compute z-scores per stimulus per cell.
        # メインループ: 刺激ごと・セルごとに z スコアを計算する。
        # ----------------------------------------------------------------
        for stim in self.stim_list_computing:
            stim_index = self.get_stim_index_of_each_trial(
                stim, stim_order, stim_num_recording, rec, fps
            )

            for cell in range(n_cells):
                stat_raw = {"base": [], "aftr": [], "aftr3sec": []}
                stat_denoised = {"base": [], "aftr": [], "aftr3sec": []}

                for trial_idx, frame in enumerate(stim_index):
                    # Determine stimulus onset frame within this recording.
                    # この記録内での刺激開始フレームを決定する。
                    stim_frame = self._get_stim_frame(
                        stim, trial_idx, tailpinch_ttl, whitenoise_ttl
                    )

                    trace = whole_trace[cell, frame : frame + n_frame_per_rec]
                    trace_test = whole_trace_for_test[
                        cell, frame : frame + n_frame_per_rec
                    ]

                    # Slice baseline and analysis windows.
                    # ベースラインと解析ウィンドウを切り出す。
                    base_trace = trace[stim_frame - fps * base_sec : stim_frame]
                    heatmap_trace = trace[
                        stim_frame - fps * base_sec : stim_frame + fps * after_sec
                    ]
                    trace_test = trace_test[
                        stim_frame - fps * base_sec : stim_frame + fps * after_sec
                    ]

                    if stim_frame + fps * after_sec > trace.shape[0]:
                        print(
                            f"Warning: Stimulus window exceeds trace length for cell {cell}, trial {trial_idx}, stim {stim}, stim_frame {stim_frame}."
                            " 刺激ウィンドウがトレースの長さを超えています。"
                        )
                        print("補完します / Padding with zeros.")
                        num_pad = fps * (base_sec + after_sec) - heatmap_trace.shape[0]
                        heatmap_trace = np.pad(
                            heatmap_trace,
                            (0, max(0, num_pad))
                        )

                    base_avg = np.mean(base_trace)
                    base_std = np.std(base_trace, ddof=0)

                    # Accumulate per-trial means for statistical test.
                    # 統計検定用にトライアルごとの平均を蓄積する。
                    stat_denoised["base"].append(
                        trace_test[: base_sec * fps].mean()
                    )
                    stat_denoised["aftr"].append(
                        trace_test[
                            (base_sec + self.stim_offset_sec) * fps : (base_sec * 2 + self.stim_offset_sec) * fps
                        ].mean()
                    )
                    stat_denoised["aftr3sec"].append(
                        trace_test[base_sec * 2 * fps : base_sec * 3 * fps].mean()
                    )

                    stat_raw["base"].append(heatmap_trace[: base_sec * fps].mean())
                    stat_raw["aftr"].append(
                        heatmap_trace[
                            (base_sec + self.stim_offset_sec) * fps : (base_sec * 2 + self.stim_offset_sec) * fps
                        ].mean()
                    )
                    stat_raw["aftr3sec"].append(
                        heatmap_trace[base_sec * 2 * fps : base_sec * 3 * fps].mean()
                    )

                    trace_all_trial_raw[cell].extend(heatmap_trace)
                    trace_all_trial_denoised[cell].extend(trace_test)

                    # Z-score normalization using baseline statistics.
                    # ベースライン統計量を用いた z スコア正規化。
                    heatmap_trace = (heatmap_trace - base_avg) / (base_std + eps)
                    zscores[stim][cell] += heatmap_trace
                    trace_all_trial[cell].extend(heatmap_trace)

                # Select trace to use for the statistical test.
                # 統計検定に使用するトレースを選択する。
                stat = stat_denoised if self.use_denoised else stat_raw
                use_length = 5 if self.test_with_five_quinine_stim and stim == "quinine" else 10
                cell_state = self.get_excitement(stat["base"][:use_length], stat["aftr"][:use_length])
                cell_state_after_stim = self.get_excitement(
                    stat["base"][:use_length], stat["aftr3sec"][:use_length]
                )

                # Optional diagnostic scatter plots per cell.
                # セルごとの任意の診断散布図。
                if self.statistical_plot:
                    self._save_statistical_plot(
                        cell, stim, stat_raw, stat_denoised,
                        cell_state, cell_state_after_stim, output_path
                    )

                # Average z-score over trials.
                # トライアル間で z スコアを平均化する。
                zscores[stim][cell] /= N_TRIALS
                excitements[stim][cell] = cell_state
                excitements_after_stim[stim][cell] = cell_state_after_stim

        # ----------------------------------------------------------------
        # Save aggregated results.
        # 集計結果を保存する。
        # ----------------------------------------------------------------
        cell_index = [i + 1 for i in range(n_cells)]

        zscores_df = pd.DataFrame(
            np.concatenate([zscores[s] for s in self.stim_list_computing], axis=1),
            index=cell_index,
        )
        excitement_df = pd.DataFrame(excitements, index=cell_index)
        excitement_as_df = pd.DataFrame(excitements_after_stim, index=cell_index)

        zscores_df.to_csv(os.path.join(output_path, "zscores.csv"))
        excitement_df.to_csv(os.path.join(output_path, "excitement.csv"))
        excitement_as_df.to_csv(os.path.join(output_path, "excitement_after_stim.csv"))

        all_trial_total_frame = (base_sec + after_sec) * fps * N_TRIALS
        for i, stim in enumerate(self.stim_list_computing):
            stim_dir = os.path.join(output_path, stim)
            os.makedirs(stim_dir, exist_ok=True)

            excitement_df[stim].to_csv(os.path.join(stim_dir, "excitement.csv"))
            pd.DataFrame(zscores[stim]).to_csv(
                os.path.join(stim_dir, "trial_wise_avgeraged_zscored_trace.csv")
            )

            col_start = i * all_trial_total_frame
            col_end = (i + 1) * all_trial_total_frame
            pd.DataFrame(
                np.array(trace_all_trial)[:, col_start:col_end]
            ).to_csv(os.path.join(stim_dir, "zscored_trace.csv"))
            pd.DataFrame(
                np.array(trace_all_trial_raw)[:, col_start:col_end]
            ).to_csv(os.path.join(stim_dir, "raw_trace.csv"))
            pd.DataFrame(
                np.array(trace_all_trial_denoised)[:, col_start:col_end]
            ).to_csv(os.path.join(stim_dir, "denoised_trace.csv"))

        pd.DataFrame(trace_all_trial).to_csv(
            os.path.join(output_path, "trace_all_trial.csv")
        )
        pd.DataFrame(trace_all_trial_raw).to_csv(
            os.path.join(output_path, "trace_all_trial_raw.csv")
        )
        pd.DataFrame(trace_all_trial_denoised).to_csv(
            os.path.join(output_path, "trace_all_trial_denoised.csv")
        )

    def _save_statistical_plot(
        self,
        cell: int,
        stim: str,
        stat_raw: dict,
        stat_denoised: dict,
        cell_state: int,
        cell_state_after_stim: int,
        output_path: str,
    ) -> None:
        """Save paired-value diagnostic plots for a single cell and stimulus.

        1 つのセルと刺激に対する対応値診断プロットを保存する。
        """
        fig, ax = plt.subplots(2, 2, figsize=(10, 10))
        cm = plt.get_cmap("viridis")

        for trial_idx in range(N_TRIALS):
            color = cm(trial_idx / N_TRIALS)
            ax[0, 0].plot(
                [0, 1],
                [stat_raw["base"][trial_idx], stat_raw["aftr"][trial_idx]],
                color=color,
            )
            ax[0, 1].plot(
                [0, 1],
                [stat_denoised["base"][trial_idx], stat_denoised["aftr"][trial_idx]],
                color=color,
            )
            ax[1, 0].plot(
                [0, 1],
                [stat_raw["base"][trial_idx], stat_raw["aftr3sec"][trial_idx]],
                color=color,
            )
            ax[1, 1].plot(
                [0, 1],
                [stat_denoised["base"][trial_idx], stat_denoised["aftr3sec"][trial_idx]],
                color=color,
            )

        fig.suptitle(
            f"cell {cell} | stim {stim} | state {cell_state} | state after stim {cell_state_after_stim}"
        )
        plot_dir = os.path.join(output_path, "statistics_plot", stim)
        os.makedirs(plot_dir, exist_ok=True)
        fig.savefig(os.path.join(plot_dir, f"cell{cell}.png"))
        plt.close(fig)

    # ------------------------------------------------------------------
    # Top-level entry point / トップレベルエントリポイント
    # ------------------------------------------------------------------

    def process_all(self) -> None:
        """Run the full z-score pipeline for every directory in dir_list.

        dir_list 内のすべてのディレクトリに対して z スコア計算パイプラインを実行する。
        """
        for dir_idx, (dir_path, protocol) in enumerate(zip(self.dir_list, self.protocol_type)):
            print("Processing directory / 処理中のディレクトリ:", dir_path)

            # Load raw and denoised traces.
            # 生トレースとデノイズトレースを読み込む。
            trace = pd.read_csv(
                os.path.join(dir_path, "result", "trace.csv"), index_col=0
            ).to_numpy()
            noise = pd.read_csv(
                os.path.join(dir_path, "result", "res.csv"), index_col=0
            ).to_numpy()
            whole_trace = trace + noise

            if protocol == "new":
                # Trim trace to the relevant analysis window.
                # 解析対象の時間ウィンドウにトレースをトリムする。
                if self.analysis_type == "control":
                    whole_trace = whole_trace[:, :6000]
                    trace = trace[:, :6000]
                elif self.analysis_type == "aversive":
                    whole_trace = whole_trace[:, 6000:]
                    trace = trace[:, 6000:]
                else:
                    raise ValueError(
                        "analysis_type には 'control' か 'aversive' を指定してください。"
                        " / analysis_type must be 'control' or 'aversive'."
                    )

                print("Trace shape / トレース形状:", whole_trace.shape)

                # Load stimulus order.
                # 刺激順序を読み込む。
                if self.analysis_type == "aversive":
                    if self.auto_collect_stim_order[dir_idx]:
                        stim_order = self.read_all_trial_stimuli_order(
                            os.path.join(dir_path, "log", "stim_order")
                        )
                    else:
                        stim_order = pd.read_csv(
                            os.path.join(dir_path, "stim.csv"), index_col=0
                        ).to_numpy().tolist()
                else:  # control
                    stim_order = [
                        ["sucrose", "whitenoise70db"] for _ in range(N_TRIALS)
                    ]

                # Load TTL onset frames.
                # TTL 開始フレームを読み込む。
                if self.analysis_type == "aversive":
                    if self.auto_collect_ttl[dir_idx]:
                        ttl_list = self.read_all_trial_stimuli_frame_list(
                            os.path.join(dir_path, "log", "ttl")
                        )
                        tailpinch_order = [
                            stim_order[t].index("tailpinch") for t in range(N_TRIALS)
                        ]
                        tailpinch_ttl = [
                            ttl_list[t][tailpinch_order[t]] for t in range(N_TRIALS)
                        ]
                        whitenoise_ttl = [DEFAULT_STIM_FRAME] * N_TRIALS
                    else:
                        ttl_df = pd.read_csv(
                            os.path.join(dir_path, "tailpinch_ttl.csv"), index_col=0
                        )
                        tailpinch_ttl = ttl_df.iloc[0].to_numpy().tolist()
                        whitenoise_ttl = (
                            ttl_df.iloc[1].to_numpy().tolist()
                            if len(ttl_df.index) > 1
                            else [DEFAULT_STIM_FRAME] * N_TRIALS
                        )
                else:  # control
                    tailpinch_ttl = [DEFAULT_STIM_FRAME] * N_TRIALS
                    whitenoise_ttl = [DEFAULT_STIM_FRAME] * N_TRIALS
            
            elif protocol == "old":
                if self.auto_collect_stim_order[dir_idx]:            
                    stim_order = self.read_all_trial_stimuli_order(os.path.join(dir_path, "log", "stim_order"))
                else:
                    stim_order = pd.read_csv(os.path.join(dir_path, "stim.csv"), index_col=0).to_numpy().tolist()

                if self.auto_collect_ttl[dir_idx]:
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

            output_subdir = os.path.join(self.output_path, os.path.basename(dir_path))
            os.makedirs(output_subdir, exist_ok=True)
            print("Stimulus order / 刺激順序:", stim_order)
            print("Tailpinch TTL / テイルピンチ TTL:", tailpinch_ttl)

            self.calc_zscore(
                whole_trace,
                trace,
                stim_order,
                tailpinch_ttl,
                whitenoise_ttl,
                output_subdir,
                len(stim_order[0]),
            )


class MergeData:
    """Merge z-score data across subjects and perform clustering analysis.

    被験体間の z スコアデータをマージしてクラスタリング解析を行うクラス。
    """

    def __init__(
        self,
        zscore_paths: list,
        excitement_paths: list,
        save_dir: str,
        stim_order: list,
        fr: int = 15,
        base_sec: int = 2,
        after_stim_sec: int = 8,
    ):
        self.base_sec = base_sec
        self.after_sec = after_stim_sec
        self.fr = fr
        self.len_each_stim = fr * (base_sec + after_stim_sec)
        self.zscore_paths = zscore_paths
        self.excitement_paths = excitement_paths
        self.stim_order = stim_order
        self.excitement = len(self.excitement_paths) > 0

        print("Z-score paths / z スコアパス:", self.zscore_paths)

        # Load and concatenate z-score data for all subjects.
        # 全被験体の z スコアデータを読み込んで結合する。
        zscore_list = []
        for zs_path in self.zscore_paths:
            per_subject = [
                pd.read_csv(
                    os.path.join(zs_path, stim, "trial_wise_avgeraged_zscored_trace.csv"),
                    index_col=0,
                )
                for stim in self.stim_order
            ]
            zscore_list.append(pd.concat(per_subject, axis=1))

        self.zscore_w = pd.concat(zscore_list, axis=0).reset_index(drop=True)

        # Load excitement labels if paths are provided.
        # パスが提供されている場合は興奮ラベルを読み込む。
        self.excitement_w = pd.DataFrame()
        if self.excitement:
            excitement_list = []
            for ex_path in self.excitement_paths:
                per_subject = [
                    pd.read_csv(
                        os.path.join(ex_path, stim, "excitement.csv"), index_col=0
                    )
                    for stim in stim_order
                ]
                excitement_list.append(pd.concat(per_subject, axis=1))
            self.excitement_w = pd.concat(excitement_list, axis=0).reset_index(drop=True)

        print("Z-score index / z スコアインデックス:", self.zscore_w.index)

        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Dimensionality reduction & clustering / 次元削減 & クラスタリング
    # ------------------------------------------------------------------

    def pca(self, for_clustering: np.ndarray = None) -> None:
        """Run PCA on z-score data (or a supplied matrix).

        z スコアデータ (または指定した行列) に対して PCA を実行する。

        Parameters / パラメータ
        ----------
        for_clustering : np.ndarray or None
            Optional alternative data matrix for PCA.
            PCA に使用する代替データ行列 (省略時は self.zscore_w を使用)。
        """
        data = for_clustering if for_clustering is not None else self.zscore_w
        pca_model = PCA(random_state=42)
        self.pca_score = pca_model.fit_transform(data)
        self.pca_cnt = pd.DataFrame(
            [
                pca_model.explained_variance_ratio_,
                pca_model.explained_variance_ratio_.cumsum(),
            ]
        )
        print(self.pca_cnt.iloc[:, :7])

    def clustering(
        self,
        pc: int,
        method: str = "ward",
        metric: str = "euclidean",
        optimal_ordering: bool = False,
    ) -> None:
        """Perform hierarchical clustering on the first `pc` principal components.

        上位 `pc` 個の主成分に対して階層的クラスタリングを実行する。

        Parameters / パラメータ
        ----------
        pc : int
            Number of principal components to use. / 使用する主成分数。
        method : str
            Linkage method (e.g., 'ward'). / 連結法。
        metric : str
            Distance metric (e.g., 'euclidean'). / 距離指標。
        optimal_ordering : bool
            Whether to use optimal leaf ordering. / 最適葉順序を使用するか。
        """
        self._pca_score = self.pca_score[:, :pc]
        score_df = pd.DataFrame(
            self._pca_score, columns=[f"p{i + 1}" for i in range(pc)]
        )

        self.z = linkage(
            score_df, method=method, metric=metric, optimal_ordering=optimal_ordering
        )
        self.cell_order = dendrogram(
            self.z,
            labels=score_df.index,
            orientation="right",
            color_threshold=1,
            link_color_func=lambda _: "black",
        )["ivl"]
        plt.axis("off")
        plt.savefig(
            os.path.join(self.save_dir, f"dendrogram_{method}_{metric}.png")
        )

        # Convert string labels to 1-based integer indices.
        # 文字列ラベルを 1 始まりの整数インデックスに変換する。
        self.cell_order = [int(label) + 1 for label in self.cell_order]

    def sort_by_clustering_result(self) -> np.ndarray:
        """Reorder z-score data according to the dendrogram leaf order.

        デンドログラムの葉順序に従って z スコアデータを並べ替える。

        Returns / 戻り値
        -------
        np.ndarray
            0-based cell indices in dendrogram order. / デンドログラム順の 0 始まりセルインデックス。
        """
        order_0based = np.array(self.cell_order) - 1
        self.zscore_w_sorted = (
            self.zscore_w.reindex(index=order_0based).reset_index(drop=True)
        )

        for stim_idx, stim in enumerate(self.stim_order):
            trace_ = self.zscore_w_sorted.iloc[
                :, stim_idx * self.len_each_stim : (stim_idx + 1) * self.len_each_stim
            ]
            trace_.index = range(1, len(trace_.index) + 1)
            trace_.columns = [
                col / self.fr - self.base_sec for col in range(trace_.shape[1])
            ]
            trace_.to_csv(os.path.join(self.save_dir, f"{stim}_zscores_sorted.csv"))

        if self.excitement:
            self.excitement_w = (
                self.excitement_w.reindex(index=order_0based).reset_index(drop=True)
            )
            self.excitement_w.to_csv(os.path.join(self.save_dir, "excitement_sorted.csv"))

        return order_0based

    def get_plot_for_each_cluster(
        self,
        stim_drawn: list,
        t: int = 4,
        criterion: str = "maxclust",
        colors: list = None,
    ):
        """Plot mean z-score traces for each hierarchical cluster.

        各階層クラスターの平均 z スコアトレースをプロットする。

        Parameters / パラメータ
        ----------
        stim_drawn : list of str
            Stimuli to include in the plot. / プロットに含める刺激リスト。
        t : int
            Cluster threshold (passed to fcluster). / クラスター閾値 (fcluster に渡す)。
        criterion : str
            Criterion for fcluster (e.g., 'maxclust'). / fcluster の基準。
        colors : list of str or None
            Line colors per stimulus. / 刺激ごとの線の色。

        Returns / 戻り値
        -------
        pd.DataFrame
            Z-score data with a 'cluster' column appended.
            'cluster' 列が追加された z スコアデータフレーム。
        """
        if colors is None:
            colors = ["red", "blue", "green", "brown"]

        clusters = fcluster(self.z, t=t, criterion=criterion)
        zscores_for_vis = self.zscore_w.copy()
        zscores_for_vis["cluster"] = clusters

        fig, ax = plt.subplots(4, t, figsize=(30, 30))

        for c in zscores_for_vis["cluster"].unique():
            zs_c = zscores_for_vis.query("cluster == @c")

            for stim_idx, stim in enumerate(stim_drawn):
                zs_c_stim = zs_c.iloc[
                    :,
                    self.len_each_stim * stim_idx : self.len_each_stim * (stim_idx + 1),
                ].to_numpy()
                # Trim to 2 seconds before stimulus onset.
                # 刺激開始 2 秒前からに切り詰める。
                zs_c_stim = zs_c_stim[:, (self.base_sec - 2) * self.fr :]

                zs_c_mean = zs_c_stim.mean(axis=0)
                zs_c_sem = zs_c_stim.std(ddof=1, axis=0) / np.sqrt(zs_c_stim.shape[0])
                x = [f / self.fr - 2 for f in range(zs_c_stim.shape[1])]
                color = colors[stim_idx]

                for row in (0, 1):
                    ax[row][c - 1].plot(x, zs_c_mean, label=stim, color=color)
                    ax[row][c - 1].fill_between(
                        x,
                        zs_c_mean + zs_c_sem,
                        zs_c_mean - zs_c_sem,
                        alpha=0.2,
                        color=color,
                    )
                    ax[row][c - 1].axvline(0, color="black", linestyle="--")
                    ax[row][c - 1].set_title(
                        f"cluster {c} | n={len(zs_c)}"
                    )
                    ax[row][c - 1].legend()
                    ax[row][c - 1].set_xlabel("time from stimulus onset (s)")
                    ax[row][c - 1].set_ylabel("z-score")
                    ax[row][c - 1].set_xlim(-2, self.after_sec)

                ax[0][c - 1].set_ylim(-2.5, 6)

        fig.savefig(os.path.join(self.save_dir, "zscores_plot_for_each_cluster.png"))
        return zscores_for_vis

    # ------------------------------------------------------------------
    # Utility methods / ユーティリティメソッド
    # ------------------------------------------------------------------

    def cumsum_mod(self, a: np.ndarray) -> np.ndarray:
        """Compute a modified cumulative sum normalised to [0, 1].

        [0, 1] に正規化された修正累積和を計算する。

        Negative increments are ignored (floored at 0) before accumulation.
        負の増分は累積前にゼロに切り捨てる。
        """
        new_a = []
        for row in a:
            cumsum = [row[0]]
            for k in range(len(row) - 1):
                cumsum.append(cumsum[-1] + max(0.0, row[k + 1]))
            cumsum_arr = np.array(cumsum)
            cumsum_arr /= cumsum_arr[-1]
            new_a.append(cumsum_arr)
        return np.array(new_a).squeeze()

    def get_time_over_th(self, a: np.ndarray, th: float) -> list:
        """Return the time (in seconds) when each cell first exceeds a threshold.

        各セルが初めて閾値を超えた時刻 (秒) を返す。

        Parameters / パラメータ
        ----------
        a : np.ndarray, shape (n_cells, n_frames)
            Normalised cumulative sum traces. / 正規化累積和トレース。
        th : float
            Threshold value. / 閾値。

        Returns / 戻り値
        -------
        list of float
            Times relative to stimulus onset. / 刺激開始からの相対時刻。
        """
        ret = []
        baseline_frames = self.base_sec * self.fr
        for row in a:
            for k, val in enumerate(row):
                if val > th:
                    if k < baseline_frames:
                        break
                    ret.append((k - baseline_frames) / self.fr)
                    break
        print(ret)
        return ret

    def calc_corr(self, cmap: str = "Blues", annot: bool = True) -> None:
        """Compute and plot the stimulus correlation matrix.

        刺激間の相関行列を計算してプロットする。

        Parameters / パラメータ
        ----------
        cmap : str
            Colormap for the heatmap. / ヒートマップのカラーマップ。
        annot : bool
            Whether to annotate cells with values. / セルに値を注釈するか。
        """
        corr = self.zscore_for_corr.corr()
        sns.heatmap(corr, cmap=cmap, annot=annot, vmax=1, vmin=-1)
        plt.savefig(os.path.join(self.save_dir, "corr_heatmap.png"))
