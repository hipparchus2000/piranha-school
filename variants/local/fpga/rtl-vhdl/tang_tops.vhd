-- Tang tops, VHDL-2008 port of variants/local/fpga/rtl/tang_tops.v.
-- Mega primary, Nano optional smoke test only. Synthesis sizing only.
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tang_nano_top is
  port (
    clk : in std_logic;
    rst_n : in std_logic;
    desc_valid : in std_logic;
    desc_ready : out std_logic;
    desc : in std_logic_vector(255 downto 0);
    desc_done : out std_logic;
    mem_req_valid : out std_logic;
    mem_req_addr : out std_logic_vector(63 downto 0);
    mem_rsp_valid : in std_logic;
    mem_rsp_data : in std_logic_vector(63 downto 0);
    defect_mask : in std_logic_vector(1 downto 0);
    tile_busy : out std_logic_vector(1 downto 0);
    reduce_result : out signed(31 downto 0);
    barrier_epoch : out std_logic_vector(15 downto 0)
  );
end entity;

architecture rtl of tang_nano_top is
  signal desc_event, active_expert : std_logic_vector(7 downto 0);
  signal barrier_done, mode_prefill, mode_ws : std_logic;
  signal kv_base : std_logic_vector(63 downto 0);
  signal acc_out : signed(31 downto 0);
  signal mesh_in_ready, mesh_out_valid : std_logic;
  signal mesh_out_data : std_logic_vector(31 downto 0);
  signal rst : std_logic;
begin
  rst <= not rst_n;
  cluster : entity work.piranha_cluster
    generic map (NTILE => 2, LANES => 8, WDEPTH => 256, ADEPTH => 64)
    port map (
      clk => clk, rst => rst,
      desc_valid => desc_valid, desc_ready => desc_ready, desc => desc,
      desc_done => desc_done, desc_event => desc_event,
      mem_req_valid => mem_req_valid, mem_req_ready => '1',
      mem_req_addr => mem_req_addr,
      mem_rsp_valid => mem_rsp_valid, mem_rsp_data => mem_rsp_data,
      defect_mask_in => defect_mask, tile_busy => tile_busy,
      barrier_epoch => barrier_epoch, barrier_done => barrier_done,
      reduce_result => reduce_result,
      acc_tile_sel => "000", acc_batch_sel => "000", acc_out => acc_out,
      mesh_in_valid => '0', mesh_in_ready => mesh_in_ready,
      mesh_in_data => (others => '0'),
      mesh_out_valid => mesh_out_valid, mesh_out_ready => '1',
      mesh_out_data => mesh_out_data,
      mode_prefill => mode_prefill, mode_weight_stationary => mode_ws,
      kv_base => kv_base, active_expert => active_expert
    );
end architecture;

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tang_mega_top is
  port (
    clk : in std_logic;
    rst_n : in std_logic;
    desc_valid : in std_logic;
    desc_ready : out std_logic;
    desc : in std_logic_vector(255 downto 0);
    desc_done : out std_logic;
    mem_req_valid : out std_logic;
    mem_req_addr : out std_logic_vector(63 downto 0);
    mem_rsp_valid : in std_logic;
    mem_rsp_data : in std_logic_vector(63 downto 0);
    defect_mask : in std_logic_vector(7 downto 0);
    tile_busy : out std_logic_vector(7 downto 0);
    reduce_result : out signed(31 downto 0);
    barrier_epoch : out std_logic_vector(15 downto 0)
  );
end entity;

architecture rtl of tang_mega_top is
  signal desc_event, active_expert : std_logic_vector(7 downto 0);
  signal barrier_done, mode_prefill, mode_ws : std_logic;
  signal kv_base : std_logic_vector(63 downto 0);
  signal acc_out : signed(31 downto 0);
  signal mesh_in_ready, mesh_out_valid : std_logic;
  signal mesh_out_data : std_logic_vector(31 downto 0);
  signal rst : std_logic;
begin
  rst <= not rst_n;
  cluster : entity work.piranha_cluster
    generic map (NTILE => 8, LANES => 16, WDEPTH => 1024, ADEPTH => 256)
    port map (
      clk => clk, rst => rst,
      desc_valid => desc_valid, desc_ready => desc_ready, desc => desc,
      desc_done => desc_done, desc_event => desc_event,
      mem_req_valid => mem_req_valid, mem_req_ready => '1',
      mem_req_addr => mem_req_addr,
      mem_rsp_valid => mem_rsp_valid, mem_rsp_data => mem_rsp_data,
      defect_mask_in => defect_mask, tile_busy => tile_busy,
      barrier_epoch => barrier_epoch, barrier_done => barrier_done,
      reduce_result => reduce_result,
      acc_tile_sel => "000", acc_batch_sel => "000", acc_out => acc_out,
      mesh_in_valid => '0', mesh_in_ready => mesh_in_ready,
      mesh_in_data => (others => '0'),
      mesh_out_valid => mesh_out_valid, mesh_out_ready => '1',
      mesh_out_data => mesh_out_data,
      mode_prefill => mode_prefill, mode_weight_stationary => mode_ws,
      kv_base => kv_base, active_expert => active_expert
    );
end architecture;
