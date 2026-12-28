"""Command-line options for `train` and `render`."""

from std.sys import argv, exit


struct Options(Movable):
    """One required argument, then any of `--name value`."""

    var input: String
    var values: Dict[String, String]

    def __init__(out self, usage: String, names: List[String]) raises:
        """Print `usage` and exit if asked to, or if there is no argument."""
        self.input = ""
        self.values = {}
        var args = argv()
        var i = 1
        while i < len(args):
            var arg = String(args[i])
            i += 1
            if arg == "--help" or arg == "-h":
                print(usage)
                exit(0)
            elif arg.startswith("--"):
                var name = String(arg.removeprefix("--"))
                if name not in names:
                    raise Error(t"there is no option {arg}; see --help")
                if i == len(args):
                    raise Error(t"{arg} needs a value; see --help")
                self.values[name] = String(args[i])
                i += 1
            elif self.input == "":
                self.input = arg
            else:
                raise Error(t"unexpected argument '{arg}'; see --help")
        if self.input == "":
            print(usage)
            exit(1)

    def text(self, name: String, default: String) raises -> String:
        return self.values[name] if name in self.values else default

    def count(self, name: String, default: Int) raises -> Int:
        """A whole number, zero or more."""
        if name not in self.values:
            return default
        var value = -1
        try:
            value = Int(self.values[name])
        except:
            pass
        if value < 0:
            raise Error(t"--{name} must be a whole number, zero or more")
        return value

    def numbers(
        self, name: String, separator: String, var default: List[Float64]
    ) raises -> List[Float64]:
        """As many numbers as `default` has, such as 1,0,-2.5."""
        if name not in self.values:
            return default^
        var result: List[Float64] = []
        try:
            for part in self.values[name].split(separator):
                result.append(Float64(part))
        except:
            pass
        if len(result) != len(default):
            raise Error(
                t"--{name} must be {len(default)} numbers separated by"
                t" '{separator}'"
            )
        return result^
