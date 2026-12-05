#ifndef GNURADIO_ALGORITHM_EXPRESSION_HPP
#define GNURADIO_ALGORITHM_EXPRESSION_HPP

#include <concepts>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <gnuradio-4.0/Logger.hpp>
#include <gnuradio-4.0/PmtTypeHelpers.hpp>
#include <gnuradio-4.0/Tag.hpp>
#include <gnuradio-4.0/annotated.hpp>
#include <gnuradio-4.0/meta/reflection.hpp>

namespace gr::algorithm {

template<typename T>
concept ExpressionValueType = std::same_as<T, float> || std::same_as<T, double>;

enum class UnknownIdentifiers : std::uint8_t { refuse, readFromTags };

enum class VectorAccess : std::uint8_t { unchecked, checked };

/**
 * An ExprTk expression over named references, bound, then compiled once:
 * the caller's variables and vectors, and a block's settings (`bindSettings`, by snake_case name and, if an identifier, `description()`).
 * With `UnknownIdentifiers::readFromTags`, not `refuse`, another identifier is a tag field by short key (`gr:` stripped), NaN until a tag carries it.
 * ExprTk needs RTTI, so only `Expression.cpp` compiles it, and code using an expression builds without RTTI.
 *   expression.bindVariable("x", sample); std::ignore = expression.compile("x > threshold && sample_rate > 1e3", UnknownIdentifiers::readFromTags);
 */
template<ExpressionValueType T>
struct Expression {
    struct TagField {
        std::string identifier;
        std::string prefixedKey;
        T*          value; // ExprTk's variable for the field
    };
    struct Compiled; // ExprTk's symbol table, expression and vector views

    std::unique_ptr<Compiled> _compiled;
    std::vector<TagField>     _tagFields;

    Expression();
    Expression(Expression&&) noexcept;
    Expression& operator=(Expression&&) noexcept;
    ~Expression();

    /// false when `name` is taken or not an identifier; `value` is read and written by reference, so it outlives the expression
    bool bindVariable(std::string_view name, T& value);

    /// the expression sees `data`, non-empty, as the vector `name` until `rebaseVector`, which may grow it up to `capacity` elements
    bool bindVector(std::string_view name, std::span<T> data, std::size_t capacity);
    void rebaseVector(std::string_view name, std::span<T> data);

    /// every error of the parse, one line each, with its position
    [[nodiscard]] std::expected<void, gr::Error> compile(std::string_view source, UnknownIdentifiers unknown = UnknownIdentifiers::refuse, VectorAccess access = VectorAccess::unchecked);

    [[nodiscard]] T evaluate();

    /// with `VectorAccess::checked`, the first access outside its vector since the last call, which read or wrote element 0 instead; empty if none
    [[nodiscard]] std::string takeVectorAccessError();

    void readTagFields(const property_map_view& tagMap) {
        for (const TagField& field : _tagFields) {
            auto found = tagMap.find(std::string_view{field.prefixedKey});
            if (found == tagMap.end()) {
                found = tagMap.find(std::string_view{field.identifier});
            }
            if (found != tagMap.end()) {
                if (const auto converted = pmt::convert_safely<T>((*found).second)) {
                    *field.value = *converted;
                }
            }
        }
    }
};

extern template struct Expression<float>;
extern template struct Expression<double>;

template<ExpressionValueType T>
void bindSettings(Expression<T>& expression, auto& block) {
    using TBlock = std::remove_cvref_t<decltype(block)>;
    refl::for_each_data_member_index<TBlock>([&](auto kIdx) {
        auto& member = refl::data_member<kIdx>(block);
        using Member = std::remove_cvref_t<decltype(member)>;
        if constexpr (AnnotatedType<Member>) {
            if constexpr (std::same_as<typename Member::value_type, T>) {
                const std::string name(refl::data_member_name<TBlock, kIdx>.view());
                expression.bindVariable(name, member.value);
                if (const std::string alias(member.description()); alias != name) {
                    std::ignore = expression.bindVariable(alias, member.value);
                }
            }
        } else if constexpr (std::same_as<Member, T>) {
            expression.bindVariable(refl::data_member_name<TBlock, kIdx>.view(), member);
        }
    });
}

} // namespace gr::algorithm

#endif // GNURADIO_ALGORITHM_EXPRESSION_HPP
